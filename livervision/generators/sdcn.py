"""Joint pretrained U-Net/ControlNet adaptation: preserved DSAD and OLS loops."""
from __future__ import annotations
import contextlib
import gc
import math
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionControlNetPipeline, ControlNetModel
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer
from livervision.generators.model_interface import GeneratorAdapter
from livervision.data.preprocessing import ImageMaskPrompt, mask_fg_threshold, clean_mask_components, liver_crop
from livervision.generators.validation import EarlyStopPolicy, RunLogger, validate_generator

class SDCNDataset(Dataset):

    def __init__(self, triples: list[ImageMaskPrompt], tokenizer: Any, size: int, prompt: str, layout: str='dsad', is_train: bool=True):
        self.triples = triples
        self.tokenizer = tokenizer
        self.size = size
        self.prompt = prompt
        self.layout = layout
        self.is_train = is_train
        self.image_transform = transforms.Compose([transforms.Resize((size, size), interpolation=transforms.InterpolationMode.LANCZOS), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
        self.mask_transform = transforms.Compose([transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST), transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        triple = self.triples[idx]
        image = Image.open(triple.image).convert('RGB')
        mask = Image.open(triple.mask).convert('L')
        if self.layout == 'ols':
            mask_bool = clean_mask_components(np.array(mask) > mask_fg_threshold('ols'))
            (img_arr, mask_bool) = liver_crop(np.array(image), mask_bool, is_train=self.is_train, rng=np.random)
            image = Image.fromarray(img_arr)
            mask = Image.fromarray(np.where(mask_bool, 255, 0).astype(np.uint8), mode='L')
        image_tensor = self.image_transform(image)
        mask_tensor = self.mask_transform(mask)
        input_ids = self.tokenizer(self.prompt, max_length=self.tokenizer.model_max_length, padding='max_length', truncation=True, return_tensors='pt').input_ids[0]
        return {'pixel_values': image_tensor, 'masks': mask_tensor, 'input_ids': input_ids}

class SDCNInference(GeneratorAdapter):
    name = 'sdcn'

    def __init__(self):
        self.unet = None
        self.vae = None
        self.text_encoder = None
        self.tokenizer = None
        self.noise_scheduler = None
        self.controlnet = None
        self._pipeline = None

    def load(self, ckpt, run_config=None, *, controlnet=None):
        """Load both learned components; never substitute a fresh ControlNet."""
        ckpt = Path(ckpt)
        if (ckpt / 'unet' / 'config.json').is_file() and (ckpt / 'controlnet' / 'config.json').is_file():
            unet_path, control_path = ckpt / 'unet', ckpt / 'controlnet'
        else:
            unet_path = ckpt
            control_path = Path(controlnet) if controlnet else ckpt.with_name(
                'last_controlnet' if ckpt.name == 'last_unet' else 'best_controlnet')
        if not (unet_path / 'config.json').is_file() or not (control_path / 'config.json').is_file():
            raise ValueError(f'Need both trained SD-CN components: {unet_path}, {control_path}')
        self._pipeline = None
        self.unet = UNet2DConditionModel.from_pretrained(str(unet_path))
        self.controlnet = ControlNetModel.from_pretrained(str(control_path))
        self.unet.eval()
        self.controlnet.eval()

    def _release_pipeline(self, run_config):
        self._pipeline = None
        gc.collect()
        if run_config.device == 'cuda':
            torch.cuda.empty_cache()

    def _init_inference_components(self, run_config):
        if self.vae is None:
            self.vae = AutoencoderKL.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='vae')
        if self.text_encoder is None:
            self.text_encoder = CLIPTextModel.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='text_encoder')
        if self.tokenizer is None:
            self.tokenizer = CLIPTokenizer.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='tokenizer')
        if self.controlnet is None:
            self.controlnet = ControlNetModel.from_pretrained('lllyasviel/control_v11p_sd15_seg')

    def _ensure_pipeline(self, run_config) -> StableDiffusionControlNetPipeline:
        if self._pipeline is not None:
            return self._pipeline
        self._init_inference_components(run_config)
        if self.unet is None:
            raise ValueError('No UNet loaded. Train a model or load a checkpoint first.')
        weight_dtype = torch.float16 if run_config.device == 'cuda' else torch.float32
        pipeline = StableDiffusionControlNetPipeline.from_pretrained('runwayml/stable-diffusion-v1-5', vae=self.vae, text_encoder=self.text_encoder, tokenizer=self.tokenizer, unet=self.unet, controlnet=self.controlnet, safety_checker=None, torch_dtype=weight_dtype)
        pipeline = pipeline.to(run_config.device)
        pipeline.set_progress_bar_config(disable=True)
        if run_config.device == 'mps':
            pipeline.enable_attention_slicing()
            pipeline.vae.enable_slicing()
        self._pipeline = pipeline
        return pipeline

    def generate(self, cond: torch.Tensor, run_config) -> torch.Tensor:
        pipeline = self._ensure_pipeline(run_config)
        weight_dtype = torch.float16 if run_config.device == 'cuda' else torch.float32
        cond_resized = F.interpolate(cond, size=(512, 512), mode='nearest')
        batch_size = cond.shape[0]
        prompts = [run_config.prompt] * batch_size
        model_settings = run_config.models[self.name]
        neg_prompt = model_settings.negative_prompt
        negative_prompts = [neg_prompt] * batch_size if neg_prompt else None
        generator = torch.Generator(device=run_config.device).manual_seed(run_config.seed) if run_config.seed is not None else None
        autocast_ctx = torch.autocast('cuda', dtype=torch.float16) if run_config.device == 'cuda' else contextlib.nullcontext()
        with torch.no_grad(), autocast_ctx:
            images = pipeline(prompts, negative_prompt=negative_prompts, image=cond_resized.to(dtype=weight_dtype), num_inference_steps=model_settings.ddim_steps, controlnet_conditioning_scale=model_settings.controlnet_conditioning_scale, guidance_scale=model_settings.guidance_scale, generator=generator).images
        tensors = []
        for img in images:
            img_resized = img.resize((cond.shape[3], cond.shape[2]), Image.LANCZOS)
            tensors.append(TF.to_tensor(img_resized))
        return torch.stack(tensors).to(run_config.device)
import gc
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import UNet2DConditionModel, DDPMScheduler
from diffusers.optimization import get_scheduler
from livervision.generators.validation import EarlyStopPolicy, RunLogger, evaluate_images, spread_subsample
from livervision.data.preprocessing import load_eval_tensors
STRATEGY = dict(strategy='joint_unet_controlnet', trainable_components=['unet', 'controlnet'], frozen_components=['vae', 'text_encoder'], initialization_unet='runwayml/stable-diffusion-v1-5/unet', initialization_controlnet='lllyasviel/control_v11p_sd15_seg', conditioning='binary liver mask repeated over three channels', loss='plain epsilon-prediction MSE', training_control_scale=1.0, interpretation='Joint domain adaptation, not exact original ControlNet-paper training.')

def configure_joint(unet, controlnet, vae, text):
    for model in (vae, text):
        model.requires_grad_(False)
        model.eval()
    for model in (unet, controlnet):
        model.requires_grad_(True)
        model.train()
    return list(unet.parameters()) + list(controlnet.parameters())

def joint_prediction(unet, controlnet, noisy, steps, text, masks):
    (down, mid) = controlnet(noisy, steps, encoder_hidden_states=text, controlnet_cond=masks, return_dict=False)
    return unet(noisy, steps, encoder_hidden_states=text, down_block_additional_residuals=down, mid_block_additional_residual=mid, return_dict=False)[0]

def save_record(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)

def save_png(tensor, path):
    from PIL import Image
    array = (tensor.detach().cpu().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(array).save(path)

class JointSDCNAdapter(SDCNInference):

    def _release_pipeline(self, run_config):
        self._pipeline = None
        gc.collect()
        if run_config.device == 'cuda':
            torch.cuda.empty_cache()

    def _save_pair(self, path, accelerator):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(self.unet).save_pretrained(path / 'unet')
        accelerator.unwrap_model(self.controlnet).save_pretrained(path / 'controlnet')
        save_record(path / 'training_strategy.json', STRATEGY)

    def train(self, fold_data, run_config, run_dir, *, smoke_only=False):
        model_settings = run_config.models[self.name]
        if not model_settings.sdcn_train_controlnet or model_settings.snr_gamma is not None or model_settings.lr_schedule != 'constant':
            raise ValueError('Joint training requires its explicit flag, plain MSE and constant LR')
        if run_config.device != 'cuda' or not torch.cuda.is_available():
            raise ValueError('Joint SD-CN requires an allocated/locally authorized CUDA GPU')
        set_seed(run_config.seed)
        out = Path(run_dir)
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'loss.jsonl').exists() or (out / 'best_unet').exists():
            raise ValueError('Existing partial attempt; inspect/preserve it before any restart')
        save_record(out / 'training_strategy.json', dict(**STRATEGY, learning_rate=model_settings.lr, max_steps=model_settings.max_steps, batch_size=model_settings.train_batch_size, eval_every=model_settings.eval_every, patience=model_settings.early_stop_patience, seed=run_config.seed, train_resolution=model_settings.train_resolution, eval_resolution=run_config.eval_resolution, dataset_layout=run_config.dataset_layout, smoke_only=smoke_only))
        accelerator = Accelerator(mixed_precision='fp16')
        self._init_inference_components(run_config)
        self.unet = UNet2DConditionModel.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='unet')
        noise_scheduler = DDPMScheduler.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='scheduler')
        if noise_scheduler.config.prediction_type != 'epsilon':
            raise ValueError('Unexpected denoising target')
        params = configure_joint(self.unet, self.controlnet, self.vae, self.text_encoder)
        optimizer = torch.optim.AdamW(params, lr=model_settings.lr)
        if {id(p) for g in optimizer.param_groups for p in g['params']} != {id(p) for p in params}:
            raise ValueError('Optimizer parameter inventory mismatch')
        self.vae.to(accelerator.device, dtype=torch.float16)
        self.text_encoder.to(accelerator.device, dtype=torch.float16)

        def seed_worker(worker_id):
            import random, numpy as np
            seed = torch.initial_seed() % 2 ** 32
            random.seed(seed)
            np.random.seed(seed)
        dataset = SDCNDataset(fold_data.train, self.tokenizer, model_settings.train_resolution, run_config.prompt, layout=run_config.dataset_layout, is_train=True)
        loader = DataLoader(dataset, batch_size=model_settings.train_batch_size, shuffle=True, num_workers=2, pin_memory=True, worker_init_fn=seed_worker)
        lr_scheduler = get_scheduler('constant', optimizer, num_warmup_steps=0, num_training_steps=model_settings.max_steps)
        (self.unet, self.controlnet, optimizer, loader, lr_scheduler) = accelerator.prepare(self.unet, self.controlnet, optimizer, loader, lr_scheduler)
        validation = spread_subsample(fold_data.val, run_config.val_gen_amount)
        (real, masks) = load_eval_tensors(validation, run_config.eval_resolution, layout=run_config.dataset_layout)
        areas = masks.float().flatten(1).mean(1).tolist()
        order = sorted(range(len(validation)), key=lambda i: (areas[i], str(validation[i].image)))
        if not order:
            raise ValueError('No validation pairs')
        indices = sorted(set((order[round(i * (len(order) - 1) / 11)] for i in range(12))))
        previews = out / 'validation_previews'
        previews.mkdir()
        save_record(previews / 'manifest.json', dict(indices=indices, pairs=[dict(image=str(t.image), mask=str(t.mask)) for t in validation], selection='Twelve area-spread validation examples, chosen before training'))
        for i in indices:
            save_png(real[i], previews / f'case_{i:03d}_reference.png')
            save_png(masks[i].expand(3, -1, -1), previews / f'case_{i:03d}_mask.png')
        policy = EarlyStopPolicy(patience=model_settings.early_stop_patience)
        logger = RunLogger(out, policy, max_steps=model_settings.max_steps, heartbeat_every=200)
        started = time.time()
        step = 0
        best_step = None
        for epoch in range(math.ceil(model_settings.max_steps / len(loader))):
            for batch in loader:
                cond = batch['masks'].to(accelerator.device).repeat(1, 3, 1, 1)
                if not torch.all((cond == 0) | (cond == 1)).item():
                    raise ValueError('Nonbinary conditioning after preprocessing')
                with torch.no_grad(), accelerator.autocast():
                    latents = self.vae.encode(batch['pixel_values'].to(torch.float16)).latent_dist.sample() * self.vae.config.scaling_factor
                    embeddings = self.text_encoder(batch['input_ids'], return_dict=False)[0]
                    noise = torch.randn_like(latents)
                    times = torch.randint(0, noise_scheduler.config.num_train_timesteps, (len(latents),), device=latents.device).long()
                    noisy = noise_scheduler.add_noise(latents, noise, times)
                with accelerator.autocast():
                    prediction = joint_prediction(self.unet, self.controlnet, noisy, times, embeddings, cond)
                    loss = F.mse_loss(prediction.float(), noise.float())
                if not torch.isfinite(loss).item():
                    raise ValueError('Nonfinite training loss')
                accelerator.backward(loss)
                if step == 0:
                    tracked = []
                    for model in (self.unet, self.controlnet):
                        grads = [p.grad for p in model.parameters() if p.grad is not None]
                        if not grads or not all((torch.isfinite(g).all().item() for g in grads)):
                            raise ValueError('Invalid gradient inventory')
                        parameter = next((p for p in model.parameters() if p.grad is not None and p.grad.abs().max().item() > 0), None)
                        if parameter is None:
                            raise ValueError('No nonzero gradients in a trained component')
                        tracked.append((parameter, parameter.detach().clone()))
                    if any((p.grad is not None for m in (self.vae, self.text_encoder) for p in m.parameters())):
                        raise ValueError('Frozen encoder acquired gradients')
                accelerator.clip_grad_norm_(params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                logger.log_loss(step, loss.item(), lr_scheduler.get_last_lr()[0])
                if step == 1:
                    if not all((not torch.equal(before, p.detach()) for (p, before) in tracked)):
                        raise ValueError('A trained component did not update')
                    save_record(out / 'gradient_check.json', dict(passed=True, unet_updated=True, controlnet_updated=True, both_nonzero_finite_gradients=True, frozen_encoders_no_gradients=True, loss=loss.item(), timestamp=time.time()))
                    del tracked
                    if smoke_only:
                        logger.close()
                        self._save_pair(out / 'smoke_checkpoint', accelerator)
                        self._release_pipeline(run_config)
                        self.load(out / 'smoke_checkpoint', run_config)
                        with torch.no_grad():
                            generated = self.generate(masks[indices[:1]].expand(-1, 3, -1, -1).to('cuda'), run_config)
                        if not torch.isfinite(generated).all().item():
                            raise ValueError('Nonfinite save/reload inference')
                        save_png(generated[0], out / 'smoke_saved_reloaded.png')
                        save_record(out / 'smoke_complete.json', dict(status='complete', both_components_saved_reloaded=True, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), finished=time.time()))
                        return out / 'smoke_checkpoint'
                if run_config.technical_max_updates and step >= run_config.technical_max_updates:
                    logger.close()
                    self._save_pair(out / 'technical_checkpoint', accelerator)
                    return out / 'technical_checkpoint'
                if step % model_settings.eval_every == 0:
                    self.unet.eval()
                    self.controlnet.eval()
                    try:
                        (metrics, generated) = evaluate_images(self, validation, run_config, n=None, batch_size=4, return_gen=True)
                        if not all((math.isfinite(float(metrics[k])) for k in ('kid_mean', 'lpips_mean', 'dreamsim_mean'))):
                            raise ValueError('Nonfinite validation score')
                        for i in indices:
                            save_png(generated[i], previews / f'case_{i:03d}_step_{step:05d}.png')
                    finally:
                        self._release_pipeline(run_config)
                        self.unet.train()
                        self.controlnet.train()
                    improved = policy.update(metrics['kid_mean'])
                    logger.log_validation(step, metrics, improved)
                    if improved:
                        best_step = step
                        self._save_pair(out / 'best_unet', accelerator)
                    save_record(out / 'joint_status.json', dict(step=step, best_step=best_step, patience_left=policy.patience_left, elapsed_s=time.time() - started, validation_metrics={k: float(metrics[k]) for k in ('kid_mean', 'lpips_mean', 'dreamsim_mean')}))
                    print(f"Joint SD-CN validation {step}: KID={metrics['kid_mean']:.4f}; selected={best_step}", flush=True)
                    del generated
                    if policy.should_stop:
                        break
                if step >= model_settings.max_steps:
                    break
            if policy.should_stop or step >= model_settings.max_steps:
                break
        logger.close()
        if not best_step:
            raise ValueError('No selected checkpoint')
        if model_settings.save_last and step != best_step:
            self._save_pair(out / 'last_unet', accelerator)
        self._release_pipeline(run_config)
        del optimizer, lr_scheduler, params, loader, accelerator
        self.unet = None
        self.controlnet = None
        gc.collect()
        torch.cuda.empty_cache()
        self.load(out / 'best_unet', run_config)
        return out / 'best_unet'

class OLSSDCNAdapter(SDCNInference):

    def train(self, fold_data, run_config, run_dir) -> Path:
        set_seed(run_config.seed)
        self._training = True
        accelerator = Accelerator(cpu=run_config.device == 'cpu', mixed_precision='fp16' if run_config.device == 'cuda' else 'no')
        model_settings = run_config.models[self.name]
        self.unet = UNet2DConditionModel.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='unet')
        self.vae = AutoencoderKL.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='vae')
        self.text_encoder = CLIPTextModel.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='text_encoder')
        self.tokenizer = CLIPTokenizer.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='tokenizer')
        self.noise_scheduler = DDPMScheduler.from_pretrained('runwayml/stable-diffusion-v1-5', subfolder='scheduler')
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        if self.controlnet is None:
            self.controlnet = ControlNetModel.from_pretrained('lllyasviel/control_v11p_sd15_seg')
        self.controlnet.requires_grad_(True)
        train_dataset = SDCNDataset(triples=fold_data.train, tokenizer=self.tokenizer, size=model_settings.train_resolution, prompt=run_config.prompt, layout=run_config.dataset_layout, is_train=True)

        def _seed_worker(worker_id: int) -> None:
            import random as _random
            s = torch.initial_seed() % 2 ** 32
            np.random.seed(s)
            _random.seed(s)
        train_dataloader = DataLoader(train_dataset, batch_size=model_settings.train_batch_size, shuffle=True, num_workers=2, pin_memory=True, worker_init_fn=_seed_worker)
        trainable_params = list(self.unet.parameters()) + list(self.controlnet.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=model_settings.lr)
        print(f'Trainable: UNet {sum((p.numel() for p in self.unet.parameters())) / 1000000.0:.0f}M + ControlNet {sum((p.numel() for p in self.controlnet.parameters())) / 1000000.0:.0f}M params @ lr={model_settings.lr}')
        lr_scheduler = get_scheduler(model_settings.lr_schedule, optimizer=optimizer, num_warmup_steps=0, num_training_steps=model_settings.max_steps)
        (self.unet, self.controlnet, optimizer, train_dataloader, lr_scheduler) = accelerator.prepare(self.unet, self.controlnet, optimizer, train_dataloader, lr_scheduler)
        weight_dtype = torch.float32
        if accelerator.mixed_precision == 'fp16':
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == 'bf16':
            weight_dtype = torch.bfloat16
        self.vae.to(accelerator.device, dtype=weight_dtype)
        self.text_encoder.to(accelerator.device, dtype=weight_dtype)
        output_dir = Path(run_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = output_dir / 'best_unet'
        best_cn_path = output_dir / 'best_controlnet'
        global_step = 0
        policy = EarlyStopPolicy(patience=model_settings.early_stop_patience)
        best_step = -1
        run_logger = RunLogger(output_dir, policy, max_steps=model_settings.max_steps, heartbeat_every=max(1, model_settings.eval_every // 10))
        epochs = math.ceil(model_settings.max_steps / len(train_dataloader))
        self.unet.train()
        self.controlnet.train()
        use_weighted_loss = model_settings.snr_gamma is not None
        print('Training...')
        for epoch in range(epochs):
            for (step, batch) in enumerate(train_dataloader):
                latents = self.vae.encode(batch['pixel_values'].to(weight_dtype)).latent_dist.sample()
                latents = latents * self.vae.config.scaling_factor
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
                noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden_states = self.text_encoder(batch['input_ids'], return_dict=False)[0]
                target = noise
                cond = batch['masks'].to(device=latents.device, dtype=weight_dtype)
                if cond.shape[1] == 1:
                    cond = cond.repeat(1, 3, 1, 1)
                if float(cond.min()) < -0.01:
                    cond = (cond + 1.0) / 2.0
                cond = cond.clamp(0.0, 1.0)
                (down_res, mid_res) = self.controlnet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states, controlnet_cond=cond, return_dict=False)
                model_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states, down_block_additional_residuals=down_res, mid_block_additional_residual=mid_res, return_dict=False)[0]
                loss = F.mse_loss(model_pred.float(), target.float(), reduction='mean')
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(list(self.unet.parameters()) + list(self.controlnet.parameters()), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                run_logger.log_loss(global_step, loss.detach().item(), lr_scheduler.get_last_lr()[0])
                if run_config.technical_max_updates and global_step >= run_config.technical_max_updates:
                    run_logger.close()
                    accelerator.unwrap_model(self.unet).save_pretrained(best_ckpt_path)
                    accelerator.unwrap_model(self.controlnet).save_pretrained(best_cn_path)
                    return best_ckpt_path
                if global_step > 0 and global_step % model_settings.eval_every == 0:
                    self.unet.eval()
                    self.controlnet.eval()
                    try:
                        metrics = validate_generator(self, fold_data, run_config)
                    finally:
                        self._release_pipeline(run_config)
                        self.unet.train()
                        self.controlnet.train()
                    kid = metrics['kid_mean']
                    print(f'Step {global_step}: Val KID = {kid:.4f}')
                    improved = policy.update(kid)
                    run_logger.log_validation(global_step, metrics, improved)
                    if improved:
                        best_step = global_step
                        accelerator.unwrap_model(self.unet).save_pretrained(best_ckpt_path)
                        accelerator.unwrap_model(self.controlnet).save_pretrained(best_cn_path)
                        print(f'Saved new best checkpoint at step {global_step}')
                    else:
                        print(f'KID did not improve. Patience left: {policy.patience_left}/{model_settings.early_stop_patience}')
                    if policy.should_stop:
                        print(f'Early stopping triggered at step {global_step}!')
                        break
                if global_step >= model_settings.max_steps:
                    break
            if policy.should_stop or global_step >= model_settings.max_steps:
                break
        run_logger.close()
        print(f"Training loop ended at step {global_step} (max_steps={model_settings.max_steps}, best KID={policy.best:.4f}, loss_path={('weighted/snr' if use_weighted_loss else 'plain-MSE')})")
        if getattr(model_settings, 'save_last', True) and global_step != best_step:
            last_path = output_dir / 'last_unet'
            accelerator.unwrap_model(self.unet).save_pretrained(last_path)
            accelerator.unwrap_model(self.controlnet).save_pretrained(output_dir / 'last_controlnet')
            print(f'Saved final weights (step {global_step}) to last_unet (best was step {best_step})')
        self._training = False
        self.controlnet = None
        self.load(best_ckpt_path)
        return best_ckpt_path
