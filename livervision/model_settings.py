"""Generator training and sampling settings; resolved values come from dataset presets."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class GeneratorSettings:
    max_steps: int = 20000
    lr: float = 1e-05
    lr_schedule: str = 'cosine'
    eval_every: int = 2000
    early_stop_patience: int = 4
    save_last: bool = True
    train_batch_size: int = 4
    train_resolution: int = 512
    ddim_steps: int = 50
    guidance_scale: float = 7.0
    controlnet_conditioning_scale: float = 1.5
    negative_prompt: str = ''
    snr_gamma: float | None = None
    sdcn_train_controlnet: bool = False
    sd_locked: bool = True
    unlock_last_n: int = 0
    train_mask_cn: bool = True
    train_image_cn: bool = True
    loss_weight_mask: float = 1.0
    loss_weight_image: float = 1.0
    loss_weight_distill: float = 1.0
    control_weight_mask: float = 1.0
    control_weight_image: float = 1.0
    decoder_lr_scale: float = 0.1
    ddim_eta: float = 0.0
    start_ckpt: str | None = None
    model_config_yaml: str | None = None
