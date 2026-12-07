"""ADC native training, sampler and checkpoint adapter."""
from __future__ import annotations
import sys
import random
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations
from livervision.generators.model_interface import GeneratorAdapter
from livervision.data.preprocessing import ImageMaskPrompt, mask_fg_threshold, clean_mask_components, liver_crop
from livervision.generators.validation import EarlyStopPolicy, ValidationCallback
_ADC_ROOT = Path(__file__).resolve().parents[2] / 'third_party' / 'adc'

def _ensure_adc_path() -> None:
    if str(_ADC_ROOT) not in sys.path:
        sys.path.insert(0, str(_ADC_ROOT))

class ControlDataset(Dataset):

    def __init__(self, triples: list[ImageMaskPrompt], prompt: str, is_train: bool=True, layout: str='dsad'):
        self.triples = triples
        self.prompt = prompt
        self.is_train = is_train
        self.layout = layout
        self._transform = albumentations.Compose([albumentations.Resize(height=384, width=384)])

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        triple = self.triples[idx]
        source_array = np.array(Image.open(triple.mask).convert('L'))
        threshold = mask_fg_threshold(self.layout)
        mask_bool = source_array > threshold
        target_np = np.array(Image.open(triple.image).convert('RGB')).astype(np.uint8)
        if self.layout == 'ols':
            mask_bool = clean_mask_components(mask_bool)
            (target_np, mask_bool) = liver_crop(target_np, mask_bool, is_train=self.is_train, rng=np.random)
        binary_array = np.where(mask_bool, 255, 0).astype(np.uint8)
        source_np = np.repeat(binary_array[:, :, None], 3, axis=2)
        preprocess = self._transform(image=target_np, mask=source_np)
        (source_res, target_res) = (preprocess['mask'], preprocess['image'])
        source_res = source_res.astype(np.float32) / 255.0
        target_res = target_res.astype(np.float32) / 127.5 - 1.0
        prompt_target = self.prompt
        if self.is_train and random.random() > 0.95:
            prompt_target = ''
        return dict(jpg=target_res, txt=prompt_target, hint=source_res)

class ADCAdapter(GeneratorAdapter):
    name = 'adc'

    def __init__(self) -> None:
        self.model = None

    def train(self, fold_data, run_config, run_dir) -> Path:
        _ensure_adc_path()
        import pytorch_lightning as pl
        from cldm.model import create_model, load_state_dict
        from pytorch_lightning import seed_everything
        seed_everything(run_config.seed, workers=True)
        self._run_config = run_config
        model_settings = run_config.models[self.name]
        yaml_path = Path(model_settings.model_config_yaml).resolve()
        ckpt_path = Path(model_settings.start_ckpt).resolve()
        print(f'Initializing ADC model from config: {yaml_path}')
        model = create_model(str(yaml_path)).cpu()
        print(f'Loading ADC start weights from: {ckpt_path}')
        model.load_state_dict(load_state_dict(str(ckpt_path), location='cpu'), strict=False)
        model.learning_rate = model_settings.lr
        model.sd_locked = model_settings.sd_locked
        model.only_mid_control = False
        model.unlock_last_n = model_settings.unlock_last_n
        model.train_mask_cn = model_settings.train_mask_cn
        model.train_image_cn = model_settings.train_image_cn
        if not model.train_mask_cn:
            model.control_model.requires_grad_(False)
        if not model.train_image_cn:
            model.image_control_model.requires_grad_(False)
        if model.sd_locked:
            model.model.diffusion_model.requires_grad_(False)
        model.decoder_lr_scale = model_settings.decoder_lr_scale
        model.loss_weight_mask = model_settings.loss_weight_mask
        model.loss_weight_image = model_settings.loss_weight_image
        model.loss_weight_distill = model_settings.loss_weight_distill
        model.control_weight_mask = model_settings.control_weight_mask
        model.control_weight_image = model_settings.control_weight_image
        model.loss_warmup_image = 0
        model.loss_warmup_distill = 0
        model.lr_warmup_steps = 0
        model.use_cosine_decay = False
        model.max_training_steps = model_settings.max_steps
        train_dataset = ControlDataset(triples=fold_data.train, prompt=run_config.prompt, is_train=True, layout=run_config.dataset_layout)
        num_workers = 0 if run_config.device in ('mps', 'cpu') else 2
        train_dataloader = DataLoader(train_dataset, batch_size=model_settings.train_batch_size, shuffle=True, num_workers=num_workers, pin_memory=run_config.device != 'cpu', drop_last=True)
        output_dir = Path(run_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = output_dir / 'best.ckpt'
        policy = EarlyStopPolicy(patience=model_settings.early_stop_patience)
        val_cb = ValidationCallback(adapter=self, fold_data=fold_data, run_config=run_config, policy=policy, best_path=best_ckpt_path)
        if run_config.device == 'mps':
            accelerator = 'mps'
            devices = 1
            precision = '32'
            grad_accum = 4
        elif run_config.device == 'cuda':
            accelerator = 'gpu'
            devices = 1
            precision = 'bf16-mixed'
            grad_accum = 4 if model_settings.train_batch_size == 1 else 1
        else:
            accelerator = 'cpu'
            devices = 1
            precision = '32'
            grad_accum = 1
        print(f'Starting PL training with accelerator={accelerator}, precision={precision}, grad_accum={grad_accum}')
        trainer = pl.Trainer(accelerator=accelerator, devices=devices, logger=False, callbacks=[val_cb], max_steps=run_config.technical_max_updates or model_settings.max_steps, accumulate_grad_batches=grad_accum, precision=precision, gradient_clip_val=1.0, enable_checkpointing=False, enable_progress_bar=False, num_sanity_val_steps=0)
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
        _ensure_adc_path()
        device = torch.device(run_config.device)
        self.model = self.model.to(device)
        self.model.eval()
        model_settings = run_config.models[self.name]
        N = cond.shape[0]
        cond_resized = F.interpolate(cond, size=(384, 384), mode='nearest').to(device)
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
        if out_h != 384 or out_w != 384:
            x = F.interpolate(x, size=(out_h, out_w), mode='bilinear', align_corners=False)
        return x.to(cond.device)

    def load(self, ckpt: Path | str, run_config=None) -> None:
        _ensure_adc_path()
        from cldm.model import create_model, load_state_dict
        run_config = run_config or getattr(self, '_run_config', None)
        if run_config is None:
            raise ValueError('Load requires an explicit generator configuration')
        model_settings = run_config.models[self.name]
        yaml_path = Path(model_settings.model_config_yaml).resolve()
        self.model = create_model(str(yaml_path))
        self.model.load_state_dict(load_state_dict(str(ckpt), location='cpu'), strict=False)
        self.model.eval()
