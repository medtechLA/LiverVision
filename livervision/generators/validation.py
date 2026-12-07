"""Shared validation KID, early stopping, checkpoint selection and training logs."""
from __future__ import annotations
import contextlib
import io
import json
import time
from pathlib import Path
import torch
import pytorch_lightning as pl
from livervision.data.preprocessing import GeneratorFoldData, load_eval_tensors, spread_subsample
from livervision.metrics.image import evaluate, iter_batches
from livervision.io import _json_safe

@contextlib.contextmanager
def _quiet_stdout():
    with contextlib.redirect_stdout(io.StringIO()):
        yield

class RunLogger:

    def __init__(self, run_dir: Path | str, policy: EarlyStopPolicy, *, max_steps: int | None=None, heartbeat_every: int | None=None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.policy = policy
        self._t0 = time.monotonic()
        self._loss_file = None
        self.max_steps = max_steps
        self.heartbeat_every = heartbeat_every
        self._hb_step = 0
        self._hb_t = self._t0
        self._hb_loss_sum = 0.0
        self._hb_loss_n = 0

    def log_loss(self, step: int, loss, lr=None) -> None:
        if self._loss_file is None:
            self._loss_file = open(self.run_dir / 'loss.jsonl', 'a', buffering=1)
        entry = {'step': int(step), 'loss': float(loss)}
        if lr is not None:
            entry['lr'] = float(lr)
        self._loss_file.write(json.dumps(_json_safe(entry)) + '\n')
        self._hb_loss_sum += float(loss)
        self._hb_loss_n += 1
        if self.heartbeat_every and step % self.heartbeat_every == 0 and (step > self._hb_step):
            now = time.monotonic()
            spm = (step - self._hb_step) / max(now - self._hb_t, 1e-09) * 60.0
            msg = f"[{time.strftime('%H:%M')}] step {step}" + (f'/{self.max_steps}' if self.max_steps else '') + f' loss={self._hb_loss_sum / max(self._hb_loss_n, 1):.4f}' + (f' lr={float(lr):.2e}' if lr is not None else '') + f' {spm:.1f} steps/min' + (f' ETA {(self.max_steps - step) / max(spm, 1e-09) / 60:.1f}h' if self.max_steps else '')
            print(msg, flush=True)
            (self._hb_step, self._hb_t) = (step, now)
            (self._hb_loss_sum, self._hb_loss_n) = (0.0, 0)

    def log_validation(self, step: int, metrics: dict, improved: bool) -> None:
        entry = {'step': int(step), **{k: float(v) for (k, v) in metrics.items()}, 'best_so_far': float(self.policy.best), 'patience_left': int(self.policy.patience_left), 'improved': bool(improved), 'elapsed_s': round(time.monotonic() - self._t0, 1)}
        with open(self.run_dir / 'history.jsonl', 'a') as f:
            f.write(json.dumps(_json_safe(entry)) + '\n')

    def close(self) -> None:
        if self._loss_file is not None:
            self._loss_file.close()
            self._loss_file = None

class EarlyStopPolicy:

    def __init__(self, patience: int):
        self.patience = patience
        self.best = float('inf')
        self.patience_left = patience
        self.should_stop = False

    def update(self, metric: float) -> bool:
        if metric < self.best:
            self.best = metric
            self.patience_left = self.patience
            return True
        self.patience_left -= 1
        if self.patience_left <= 0:
            self.should_stop = True
        return False

def evaluate_images(adapter, triples, run_config, *, n: int | None=None, batch_size: int=4, return_gen: bool=False, on_batch=None):
    (images, masks) = load_eval_tensors(triples, run_config.eval_resolution, layout=getattr(run_config, 'dataset_layout', 'dsad'))
    total = images.shape[0]
    n = total if n is None else min(n, total)
    real = images[:n].to(run_config.device)
    conditioning_masks = masks[:n].to(run_config.device)
    gen_chunks = []
    for i in range(0, n, batch_size):
        with _quiet_stdout():
            gen_chunks.append(adapter.generate(conditioning_masks[i:i + batch_size], run_config))
    generated_images = torch.cat(gen_chunks, dim=0).to(run_config.device)
    stream = iter_batches(generated_images, real, conditioning_masks, batch_size=batch_size, check=True)
    metrics = evaluate(stream, run_config, on_batch=on_batch)
    return (metrics, generated_images) if return_gen else metrics

def validate_generator(adapter, fold_data: GeneratorFoldData, run_config, *, batch_size: int=4) -> dict:
    val = spread_subsample(fold_data.val, run_config.val_gen_amount)
    return evaluate_images(adapter, val, run_config, n=None, batch_size=batch_size)

class ValidationCallback(pl.Callback):

    def __init__(self, adapter, fold_data: GeneratorFoldData, run_config, policy: EarlyStopPolicy, best_path: Path | str):
        super().__init__()
        self.adapter = adapter
        self.fold_data = fold_data
        self.run_config = run_config
        self.policy = policy
        self.best_path = Path(best_path)
        model_settings = run_config.models[adapter.name]
        self.eval_every = model_settings.eval_every
        self.save_last = getattr(model_settings, 'save_last', True)
        self._last_run_step = -1
        self._last_loss_step = -1
        self._best_step = -1
        self.logger = RunLogger(self.best_path.parent, policy, max_steps=model_settings.max_steps, heartbeat_every=max(1, model_settings.eval_every // 10))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if trainer.is_global_zero and step > 0 and (step != self._last_loss_step):
            self._last_loss_step = step
            loss = outputs.get('loss') if isinstance(outputs, dict) else outputs
            if loss is not None:
                opts = trainer.optimizers
                lr = opts[0].param_groups[0]['lr'] if opts else None
                self.logger.log_loss(step, loss, lr)
        if self.run_config.technical_max_updates:
            return
        if step <= 0 or step % self.eval_every != 0 or step == self._last_run_step:
            return
        self._last_run_step = step
        if not trainer.is_global_zero:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                stop_tensor = torch.zeros(1, device=pl_module.device, dtype=torch.int32)
                torch.distributed.broadcast(stop_tensor, src=0)
                trainer.should_stop = bool(stop_tensor.item())
            return
        was_training = pl_module.training
        pl_module.eval()
        print(f'\nRunning validation at step {step}...')
        try:
            self.adapter.model = pl_module
            metrics = validate_generator(self.adapter, self.fold_data, self.run_config)
            kid = metrics['kid_mean']
            print(f'[validation] step={step} KID = {kid:.4f}')
            improved = self.policy.update(kid)
            self.logger.log_validation(step, metrics, improved)
            if improved:
                self._best_step = step
                self.best_path.parent.mkdir(parents=True, exist_ok=True)
                trainer.save_checkpoint(str(self.best_path))
                print(f'Saved new best checkpoint at step {step} with KID={kid:.4f}')
            else:
                print(f'KID did not improve (best={self.policy.best:.4f}). Patience left: {self.policy.patience_left}')
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                stop_val = 1 if self.policy.should_stop else 0
                stop_tensor = torch.tensor([stop_val], device=pl_module.device, dtype=torch.int32)
                torch.distributed.broadcast(stop_tensor, src=0)
                trainer.should_stop = bool(stop_tensor.item())
            else:
                trainer.should_stop = self.policy.should_stop
        finally:
            if was_training:
                pl_module.train()
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                try:
                    torch.mps.empty_cache()
                except (AttributeError, RuntimeError):
                    pass

    def on_train_end(self, trainer, pl_module):
        self.logger.close()
        if self.run_config.technical_max_updates and trainer.is_global_zero:
            trainer.save_checkpoint(str(self.best_path))
            return
        if not trainer.is_global_zero or not self.save_last:
            return
        step = trainer.global_step
        if step == self._best_step:
            print(f'Final step {step} is the best step — last.ckpt not needed')
            return
        last_path = self.best_path.parent / 'last.ckpt'
        trainer.save_checkpoint(str(last_path))
        print(f'Saved final weights (step {step}) to {last_path.name} (best was step {self._best_step})')
