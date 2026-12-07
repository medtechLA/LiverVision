"""SIAMESE native training, sampler and checkpoint adapter."""
from __future__ import annotations
import sys
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from livervision.generators.model_interface import GeneratorAdapter
from livervision.generators.adc import ControlDataset
from livervision.generators.validation import EarlyStopPolicy, ValidationCallback
_SIAMESE_ROOT = Path(__file__).resolve().parents[2] / 'third_party' / 'siamese'

def _ensure_siamese_path() -> None:
    cldm = sys.modules.get('cldm')
    if cldm is not None:
        origins = list(getattr(cldm, '__path__', []) or [])
        f = getattr(cldm, '__file__', None)
        if f:
            origins.append(f)
        if origins and (not any((str(_SIAMESE_ROOT) in o for o in origins))):
            raise RuntimeError(f"A foreign 'cldm' package is already imported in this process (origins={origins!r}). Run ADC and Si-Diff in separate processes.")
    if str(_SIAMESE_ROOT) not in sys.path:
        sys.path.insert(0, str(_SIAMESE_ROOT))

def _patch_ddim_device_portable() -> None:
    from ldm.models.diffusion.ddim import DDIMSampler
    if getattr(DDIMSampler, '_unified_device_portable', False):
        return

    def register_buffer(self, name, attr):
        if type(attr) == torch.Tensor:
            dev = self.model.device
            if dev.type != 'cuda' and attr.dtype == torch.float64:
                attr = attr.float()
            attr = attr.to(dev)
        setattr(self, name, attr)
    DDIMSampler.register_buffer = register_buffer
    DDIMSampler._unified_device_portable = True

class SiameseAdapter(GeneratorAdapter):
    name = 'siamese'

    def __init__(self) -> None:
        self.model = None

    def train(self, fold_data, run_config, run_dir) -> Path:
        _ensure_siamese_path()
        import pytorch_lightning as pl
        from pytorch_lightning import seed_everything
        from pytorch_lightning.callbacks import Callback
        from cldm.model import create_model, load_state_dict
        seed_everything(run_config.seed, workers=True)
        self._run_config = run_config
        model_settings = run_config.models[self.name]
        yaml_path = Path(model_settings.model_config_yaml).resolve()
        ckpt_path = Path(model_settings.start_ckpt).resolve()
        print(f'Initializing Siamese model from config: {yaml_path}')
        model = create_model(str(yaml_path)).cpu()
        print(f'Loading Siamese start weights from: {ckpt_path}')
        model.load_state_dict(load_state_dict(str(ckpt_path), location='cpu'), strict=True)
        model.learning_rate = model_settings.lr
        model.sd_locked = model_settings.sd_locked
        model.only_mid_control = False

        class CosineScheduler(Callback):

            def __init__(self, initial_lr: float, max_steps: int):
                self.initial_lr = initial_lr
                self.max_steps = max(1, max_steps)

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                step = trainer.global_step
                cos_decay = 0.5 * (1.0 + math.cos(math.pi * step / self.max_steps))
                new_lr = self.initial_lr * cos_decay
                for pg in pl_module.optimizers().param_groups:
                    pg['lr'] = new_lr
        train_dataset = ControlDataset(triples=fold_data.train, prompt=run_config.prompt, is_train=True, layout=run_config.dataset_layout)
        num_workers = 0 if run_config.device in ('mps', 'cpu') else 2
        train_dataloader = DataLoader(train_dataset, batch_size=model_settings.train_batch_size, shuffle=True, num_workers=num_workers, pin_memory=run_config.device != 'cpu', drop_last=True)
        output_dir = Path(run_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = output_dir / 'best.ckpt'
        policy = EarlyStopPolicy(patience=model_settings.early_stop_patience)
        val_cb = ValidationCallback(adapter=self, fold_data=fold_data, run_config=run_config, policy=policy, best_path=best_ckpt_path)
        cosine_cb = CosineScheduler(initial_lr=model_settings.lr, max_steps=model_settings.max_steps)
        if run_config.device == 'mps':
            (accelerator, devices, precision) = ('mps', 1, '32')
            grad_accum = 4
        elif run_config.device == 'cuda':
            (accelerator, devices, precision) = ('gpu', 1, 'bf16-mixed')
            grad_accum = 4 if model_settings.train_batch_size == 1 else 1
        else:
            (accelerator, devices, precision) = ('cpu', 1, '32')
            grad_accum = 1
        print(f'Starting PL training with accelerator={accelerator}, precision={precision}, grad_accum={grad_accum}')
        trainer = pl.Trainer(accelerator=accelerator, devices=devices, logger=False, callbacks=[cosine_cb, val_cb], max_steps=run_config.technical_max_updates or model_settings.max_steps, accumulate_grad_batches=grad_accum, precision=precision, gradient_clip_val=1.0, enable_checkpointing=False, enable_progress_bar=False, num_sanity_val_steps=0, deterministic=True)
        self.model = model
        trainer.fit(model, train_dataloader)
        if best_ckpt_path.exists():
            print(f'Loading best checkpoint from: {best_ckpt_path}')
            self.load(best_ckpt_path, run_config)
        else:
            print('No best checkpoint was saved; leaving model in its current state.')
        return best_ckpt_path

    def generate(self, cond: torch.Tensor, run_config) -> torch.Tensor:
        if self.model is None:
            raise ValueError('No model loaded or trained. Call train() or load() first.')
        _ensure_siamese_path()
        _patch_ddim_device_portable()
        device = torch.device(run_config.device)
        self.model = self.model.to(device)
        self.model.eval()
        cond_stage = getattr(self.model, 'cond_stage_model', None)
        if cond_stage is not None and hasattr(cond_stage, 'device'):
            cond_stage.device = device
        model_settings = run_config.models[self.name]
        N = cond.shape[0]
        res = model_settings.train_resolution
        cond_resized = F.interpolate(cond, size=(res, res), mode='nearest').to(device)
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            mps_rng_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        except (AttributeError, RuntimeError):
            mps_rng_state = None
        torch.manual_seed(run_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_config.seed)
        if torch.backends.mps.is_available():
            try:
                torch.mps.manual_seed(run_config.seed)
            except (AttributeError, RuntimeError):
                pass
        try:
            with torch.no_grad():
                with self.model.ema_scope():
                    c = self.model.get_learned_conditioning([run_config.prompt] * N)
                    uc_cross = self.model.get_unconditional_conditioning(N)
                    cond_d = {'c_concat': [cond_resized], 'c_crossattn': [c]}
                    uc = {'c_concat': [cond_resized], 'c_crossattn': [uc_cross]}
                    (samples, _) = self.model.sample_log(cond_d, batch_size=N, ddim=True, ddim_steps=model_settings.ddim_steps, eta=model_settings.ddim_eta, unconditional_guidance_scale=model_settings.guidance_scale, unconditional_conditioning=uc)
                    x = self.model.decode_first_stage(samples)
                    x = (x.clamp(-1.0, 1.0) + 1.0) / 2.0
        finally:
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
            if mps_rng_state is not None:
                try:
                    torch.mps.set_rng_state(mps_rng_state)
                except (AttributeError, RuntimeError):
                    pass
        (out_h, out_w) = (cond.shape[2], cond.shape[3])
        if x.shape[2] != out_h or x.shape[3] != out_w:
            x = F.interpolate(x, size=(out_h, out_w), mode='bilinear', align_corners=False)
        return x.to(cond.device)

    def load(self, ckpt: Path | str, run_config=None) -> None:
        _ensure_siamese_path()
        from cldm.model import create_model, load_state_dict
        run_config = run_config or getattr(self, '_run_config', None)
        if run_config is None:
            raise ValueError('Load requires an explicit generator configuration')
        model_settings = run_config.models[self.name]
        yaml_path = Path(model_settings.model_config_yaml).resolve()
        self.model = create_model(str(yaml_path))
        self.model.load_state_dict(load_state_dict(str(ckpt), location='cpu'), strict=False)
        self.model.eval()
