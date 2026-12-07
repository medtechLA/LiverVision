import einops
import logging
import os
import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

from ldm.modules.diffusionmodules.util import (
    conv_nd,
    linear,
    zero_module,
    timestep_embedding,
)

from einops import rearrange, repeat
from torchvision.utils import make_grid
from ldm.modules.attention import SpatialTransformer
from ldm.modules.diffusionmodules.openaimodel import UNetModel, TimestepEmbedSequential, ResBlock, Downsample, AttentionBlock
from ldm.models.diffusion.ddpm import LatentDiffusion
from ldm.util import log_txt_as_img, exists, instantiate_from_config, default
from ldm.models.diffusion.ddim import DDIMSampler

import copy
from cldm.dhi import FeatureExtractor


class ControlledUnetModel(UNetModel):
    def forward(self, x, timesteps=None, context=None, control=None, image_control=None, only_mid_control=False, **kwargs):
        hs = []
        with torch.no_grad():
            t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
            emb = self.time_embed(t_emb)
            h = x.type(self.dtype)
            for module in self.input_blocks:
                h = module(h, emb, context)
                hs.append(h)
            h = self.middle_block(h, emb, context)

        if image_control is not None:
            # NOTE: deepcopy doubles GPU feature memory. Necessary because both
            # branches (mask + image ControlNet) need independent decoder paths.
            image_h = copy.deepcopy(h)
            image_hs = copy.deepcopy(hs)

        if control is not None:
            h += control.pop()

        if image_control is not None:
            image_h += image_control.pop()

        for i, module in enumerate(self.output_blocks):
            if only_mid_control or control is None:
                h = torch.cat([h, hs.pop()], dim=1)
            else:
                h = torch.cat([h, hs.pop() + control.pop()], dim=1)
            h = module(h, emb, context)

        if image_control is not None:
            for i, module in enumerate(self.image_output_blocks):
                if only_mid_control or image_control is None:
                    image_h = torch.cat([image_h, image_hs.pop()], dim=1)
                else:
                    image_h = torch.cat([image_h, image_hs.pop() + image_control.pop()], dim=1)
                image_h = module(image_h, emb, context)
            image_h = image_h.type(x.dtype)

        h = h.type(x.dtype)
        if image_control is not None:
            if self.training:
                return self.out(h), self.image_out(image_h)
            else:
                return self.image_out(image_h)
        else:
            return self.out(h)


class ControlNet(nn.Module):
    def __init__(
            self,
            image_size,
            in_channels,
            model_channels,
            hint_channels,
            num_res_blocks,
            attention_resolutions,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=-1,
            num_head_channels=-1,
            num_heads_upsample=-1,
            use_scale_shift_norm=False,
            resblock_updown=False,
            use_new_attention_order=False,
            use_spatial_transformer=False,  # custom transformer support
            transformer_depth=1,  # custom transformer support
            context_dim=None,  # custom transformer support
            n_embed=None,  # custom support for prediction of discrete ids into codebook of first stage vq model
            legacy=True,
            disable_self_attentions=None,
            num_attention_blocks=None,
            disable_middle_self_attn=False,
            use_linear_in_transformer=False,
    ):
        super().__init__()
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        if num_heads == -1:
            assert num_head_channels != -1, 'Either num_heads or num_head_channels has to be set'

        if num_head_channels == -1:
            assert num_heads != -1, 'Either num_heads or num_head_channels has to be set'

        self.dims = dims
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        if isinstance(num_res_blocks, int):
            self.num_res_blocks = len(channel_mult) * [num_res_blocks]
        else:
            if len(num_res_blocks) != len(channel_mult):
                raise ValueError("provide num_res_blocks either as an int (globally constant) or "
                                 "as a list/tuple (per-level) with the same length as channel_mult")
            self.num_res_blocks = num_res_blocks
        if disable_self_attentions is not None:
            # should be a list of booleans, indicating whether to disable self-attention in TransformerBlocks or not
            assert len(disable_self_attentions) == len(channel_mult)
        if num_attention_blocks is not None:
            assert len(num_attention_blocks) == len(self.num_res_blocks)
            assert all(map(lambda i: self.num_res_blocks[i] >= num_attention_blocks[i], range(len(num_attention_blocks))))
            print(f"Constructor of UNetModel received num_attention_blocks={num_attention_blocks}. "
                  f"This option has LESS priority than attention_resolutions {attention_resolutions}, "
                  f"i.e., in cases where num_attention_blocks[i] > 0 but 2**i not in attention_resolutions, "
                  f"attention will still not be set.")

        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self.zero_convs = nn.ModuleList([self.make_zero_conv(model_channels)])

        # self.input_hint_block = TimestepEmbedSequential(
        #     conv_nd(dims, hint_channels, 16, 3, padding=1), # (B, 16, H, W)
        #     nn.SiLU(),
        #     conv_nd(dims, 16, 16, 3, padding=1), # (B, 16, H, W)
        #     nn.SiLU(),
        #     conv_nd(dims, 16, 32, 3, padding=1, stride=2), # (B, 32, H/2, W/2)
        #     nn.SiLU(),
        #     conv_nd(dims, 32, 32, 3, padding=1), # (B, 32, H/2, W/2)
        #     nn.SiLU(),
        #     conv_nd(dims, 32, 96, 3, padding=1, stride=2), # (B, 96, H/4, W/4)
        #     nn.SiLU(),
        #     conv_nd(dims, 96, 96, 3, padding=1), # (B, 96, H/4, W/4)
        #     nn.SiLU(),
        #     conv_nd(dims, 96, 256, 3, padding=1, stride=2), # (B, 256, H/8, W/8)
        #     nn.SiLU(),
        #     zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
        # )

        self.input_hint_block = TimestepEmbedSequential(
            FeatureExtractor(hint_channels),
            zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
        )

        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for nr in range(self.num_res_blocks[level]):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    if exists(disable_self_attentions):
                        disabled_sa = disable_self_attentions[level]
                    else:
                        disabled_sa = False

                    if not exists(num_attention_blocks) or nr < num_attention_blocks[level]:
                        layers.append(
                            AttentionBlock(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads,
                                num_head_channels=dim_head,
                                use_new_attention_order=use_new_attention_order,
                            ) if not use_spatial_transformer else SpatialTransformer(
                                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                                disable_self_attn=disabled_sa, use_linear=use_linear_in_transformer,
                                use_checkpoint=use_checkpoint
                            )
                        )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self.zero_convs.append(self.make_zero_conv(ch))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                self.zero_convs.append(self.make_zero_conv(ch))
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            # num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(  # always uses a self-attn
                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                disable_self_attn=disable_middle_self_attn, use_linear=use_linear_in_transformer,
                use_checkpoint=use_checkpoint
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self.middle_block_out = self.make_zero_conv(ch)
        self._feature_size += ch

    def make_zero_conv(self, channels):
        return TimestepEmbedSequential(zero_module(conv_nd(self.dims, channels, channels, 1, padding=0)))

    def forward(self, x, hint, timesteps, context, **kwargs):
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)

        guided_hint = self.input_hint_block(hint, emb, context)

        outs = []

        h = x.type(self.dtype)
        for module, zero_conv in zip(self.input_blocks, self.zero_convs):
            if guided_hint is not None:
                h = module(h, emb, context)
                h += guided_hint
                guided_hint = None
            else:
                h = module(h, emb, context)
            outs.append(zero_conv(h, emb, context))

        h = self.middle_block(h, emb, context)
        outs.append(self.middle_block_out(h, emb, context))

        return outs


class ControlLDM(LatentDiffusion):

    def __init__(self, control_stage_config, image_control_stage_config, control_key, only_mid_control, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.control_model = instantiate_from_config(control_stage_config)
        self.image_control_model = instantiate_from_config(image_control_stage_config)
        self.control_key = control_key
        self.only_mid_control = only_mid_control
        self.control_scales = [1.0] * 13

    @torch.no_grad()
    def get_input(self, batch, k, bs=None, *args, **kwargs):
        x, c = super().get_input(batch, self.first_stage_key, *args, **kwargs)
        control_mask = batch[self.control_key]
        if bs is not None:
            control_mask = control_mask[:bs]
        control_mask = control_mask.to(self.device)
        control_mask = einops.rearrange(control_mask, 'b h w c -> b c h w')
        control_mask = control_mask.to(memory_format=torch.contiguous_format).float()

        control_image = (batch["jpg"] + 1.0) / 2.0
        if bs is not None:
            control_image = control_image[:bs]
        control_image = control_image.to(self.device)
        control_image = einops.rearrange(control_image, 'b h w c -> b c h w')
        control_image = control_image.to(memory_format=torch.contiguous_format).float()

        return x, dict(c_crossattn=[c], c_concat_mask=[control_mask], c_concat_image=[control_image])

    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model
        cond_txt = torch.cat(cond['c_crossattn'], 1)

        if cond['c_concat'] is None:
            eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt, control=None, only_mid_control=self.only_mid_control)
        else:
            control = self.control_model(x=x_noisy, hint=torch.cat(cond['c_concat'], 1), timesteps=t, context=cond_txt)
            control = [c * scale for c, scale in zip(control, self.control_scales)]

            if 'c_concat_image' in cond:
                # Control signal mixing weights — paper uses 1:1 (c_mix = c_mask + c_image)
                # Configurable via model attributes set from training presets
                control_weights_mask = getattr(self, 'control_weight_mask', 1.0)
                control_weights_image = getattr(self, 'control_weight_image', 0.25)
                control_image = self.image_control_model(x=x_noisy, hint=torch.cat(cond['c_concat_image'], 1), timesteps=t, context=cond_txt)
                control_image = [c * scale for c, scale in zip(control_image, self.control_scales)]
                control_image = [control_weights_mask * c_mask + control_weights_image * c_image for c_mask, c_image in zip(control, control_image)]
            else:
                control_image = None

            eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt, control=control, image_control=control_image, only_mid_control=self.only_mid_control)

        return eps

    @torch.no_grad()
    def get_unconditional_conditioning(self, N):
        return self.get_learned_conditioning([""] * N)

    @torch.no_grad()
    def log_images(self, batch, N=4, n_row=2, sample=False, ddim_steps=50, ddim_eta=0.0, return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=False, unconditional_guidance_scale=9.0, unconditional_guidance_label=None,
                   use_ema_scope=True,
                   **kwargs):
        use_ddim = ddim_steps is not None

        # A5: allow N override via env var (default keeps signature value).
        # Set ADC_LOG_IMAGES_N=2 during training to halve sampling cost
        # (~2x speedup per log_images call). Tutorial inference scripts
        # pass N explicitly, so they are unaffected unless the env var
        # is set in their environment.
        N = int(os.environ.get("ADC_LOG_IMAGES_N", N))
        # A1 inference speedup: run sampling + VAE decode under autocast.
        # Matches Maxim's diffusers fp16 pattern; weights stay fp32 so training is unaffected.
        # CUDA -> bf16 (matches training's bf16-mixed; better range than fp16 on H100/A100, no NaN risk).
        # MPS  -> bf16 (well-supported on Apple Silicon; fp16 would underflow at small magnitudes).
        # CPU/other -> autocast disabled.
        device_type = self.device.type
        if device_type in ("cuda", "mps"):
            autocast_dtype = torch.bfloat16
            autocast_enabled = True
        else:
            autocast_dtype = torch.float32
            autocast_enabled = False

        # C4: fix seed for log_images sampling so the same masks/noise are
        # used across log calls -> visual progress is comparable across steps.
        # Save & restore RNG state so training_step's RNG is not polluted.
        log_images_seed = int(os.environ.get("ADC_LOG_IMAGES_SEED", "42"))
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            mps_rng_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        except (AttributeError, RuntimeError):
            mps_rng_state = None
        torch.manual_seed(log_images_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(log_images_seed)

        try:
            with torch.autocast(device_type=device_type, dtype=autocast_dtype, enabled=autocast_enabled):
                log = dict()
                z, c = self.get_input(batch, self.first_stage_key, bs=N)
                c_cat_mask, c_cat_image, c = c["c_concat_mask"][0][:N], c["c_concat_image"][0][:N], c["c_crossattn"][0][:N]
                N = min(z.shape[0], N)
                n_row = min(z.shape[0], n_row)
                log["control_mask"] = c_cat_mask * 2.0 - 1.0
                log["control_image"] = c_cat_image * 2.0 - 1.0
                log["conditioning"] = log_txt_as_img((384, 384), batch[self.cond_stage_key], size=16)

                if plot_diffusion_rows:
                    # get diffusion row
                    diffusion_row = list()
                    z_start = z[:n_row]
                    for t in range(self.num_timesteps):
                        if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                            t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                            t = t.to(self.device).long()
                            noise = torch.randn_like(z_start)
                            z_noisy = self.q_sample(x_start=z_start, t=t, noise=noise)
                            diffusion_row.append(self.decode_first_stage(z_noisy))

                    diffusion_row = torch.stack(diffusion_row)  # n_log_step, n_row, C, H, W
                    diffusion_grid = rearrange(diffusion_row, 'n b c h w -> b n c h w')
                    diffusion_grid = rearrange(diffusion_grid, 'b n c h w -> (b n) c h w')
                    diffusion_grid = make_grid(diffusion_grid, nrow=diffusion_row.shape[0])
                    log["diffusion_row"] = diffusion_grid

                if sample:
                    # get denoise row
                    samples, z_denoise_row = self.sample_log(cond={"c_concat": [c_cat_mask], "c_crossattn": [c]},
                                                             batch_size=N, ddim=use_ddim,
                                                             ddim_steps=ddim_steps, eta=ddim_eta)
                    x_samples = self.decode_first_stage(samples)
                    log["samples"] = x_samples
                    if plot_denoise_rows:
                        denoise_grid = self._get_denoise_row_from_list(z_denoise_row)
                        log["denoise_row"] = denoise_grid

                if unconditional_guidance_scale > 1.0:
                    uc_cross = self.get_unconditional_conditioning(N)
                    uc_cat = c_cat_mask  # torch.zeros_like(c_cat)
                    uc_full = {"c_concat": [uc_cat], "c_crossattn": [uc_cross]}
                    samples_cfg, _ = self.sample_log(cond={"c_concat": [c_cat_mask], "c_crossattn": [c]},
                                                     batch_size=N, ddim=use_ddim,
                                                     ddim_steps=ddim_steps, eta=ddim_eta,
                                                     unconditional_guidance_scale=unconditional_guidance_scale,
                                                     unconditional_conditioning=uc_full,
                                                     )
                    x_samples_cfg = self.decode_first_stage(samples_cfg)
                    log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}_mask"] = x_samples_cfg

                    # A4: skip the dual-CN (mask+image) sampling chain when the
                    # env var ADC_LOG_IMAGES_SKIP_DUAL_CN=1 is set. Halves
                    # log_images cost when only the mask-only "production" path
                    # matters (e.g. during Phase 1 mask-only training, or for
                    # quick visual sanity checks). Default keeps both paths.
                    if os.environ.get("ADC_LOG_IMAGES_SKIP_DUAL_CN", "0") != "1":
                        uc_cat_image = c_cat_image  # torch.zeros_like(c_cat_1)
                        uc_full = {"c_concat": [uc_cat], "c_concat_image": [uc_cat_image], "c_crossattn": [uc_cross]}
                        samples_cfg_image, _ = self.sample_log(cond={"c_concat": [c_cat_mask], "c_concat_image": [c_cat_image], "c_crossattn": [c]},
                                                         batch_size=N, ddim=use_ddim,
                                                         ddim_steps=ddim_steps, eta=ddim_eta,
                                                         unconditional_guidance_scale=unconditional_guidance_scale,
                                                         unconditional_conditioning=uc_full,
                                                         )
                        x_samples_cfg_image = self.decode_first_stage(samples_cfg_image)
                        log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}_image"] = x_samples_cfg_image

        finally:
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
            if mps_rng_state is not None:
                try:
                    torch.mps.set_rng_state(mps_rng_state)
                except (AttributeError, RuntimeError):
                    pass

        return log

    @torch.no_grad()
    def sample_log(self, cond, batch_size, ddim, ddim_steps, **kwargs):
        ddim_sampler = DDIMSampler(self)
        b, c, h, w = cond["c_concat"][0].shape
        shape = (self.channels, h // 8, w // 8)
        samples, intermediates = ddim_sampler.sample(ddim_steps, batch_size, shape, cond, verbose=False, **kwargs)
        return samples, intermediates

    def configure_optimizers(self):
        lr = self.learning_rate
        train_mask_cn  = getattr(self, 'train_mask_cn', True)
        train_image_cn = getattr(self, 'train_image_cn', True)
        unlock_last_n  = getattr(self, 'unlock_last_n', 0)
        decoder_lr_scale = getattr(self, 'decoder_lr_scale', 0.1)

        param_groups = []

        # Mask ControlNet — frozen in Phase 2 (acts as fixed teacher)
        if train_mask_cn:
            param_groups.append(
                {"params": list(self.control_model.parameters()), "lr": lr}
            )

        # Only include image ControlNet when it will receive gradients
        if train_image_cn:
            param_groups.append(
                {"params": list(self.image_control_model.parameters()), "lr": lr}
            )

        if not self.sd_locked:
            # Partial unfreezing: only last N decoder blocks (+ final convs)
            n_total = len(self.model.diffusion_model.output_blocks)
            n_unlock = unlock_last_n if unlock_last_n > 0 else n_total
            decoder_params = []
            for i in range(n_total - n_unlock, n_total):
                decoder_params += list(self.model.diffusion_model.output_blocks[i].parameters())
                # Only include image decoder blocks when image CN is being trained
                if train_image_cn:
                    decoder_params += list(self.model.diffusion_model.image_output_blocks[i].parameters())
            decoder_params += list(self.model.diffusion_model.out.parameters())
            if train_image_cn:
                decoder_params += list(self.model.diffusion_model.image_out.parameters())
            param_groups.append(
                {"params": decoder_params, "lr": lr * decoder_lr_scale, "weight_decay": 0.0}
            )

        opt = torch.optim.AdamW(param_groups)

        # LR scheduler: warmup + cosine decay (used by paper_faithful_v2+)
        use_cosine = getattr(self, 'use_cosine_decay', False)
        lr_warmup = getattr(self, 'lr_warmup_steps', 0)

        if use_cosine or lr_warmup > 0:
            max_steps = getattr(self, 'max_training_steps', 30000)
            sched_list, milestones = [], []

            if lr_warmup > 0:
                sched_list.append(torch.optim.lr_scheduler.LinearLR(
                    opt, start_factor=0.1, end_factor=1.0, total_iters=lr_warmup
                ))
                milestones.append(lr_warmup)

            if use_cosine:
                cosine_steps = max(1, max_steps - lr_warmup)
                sched_list.append(torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=cosine_steps, eta_min=1e-7
                ))

            if len(sched_list) > 1:
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    opt, schedulers=sched_list, milestones=milestones
                )
            else:
                scheduler = sched_list[0]

            return {
                "optimizer": opt,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1,
                }
            }

        return opt

    def low_vram_shift(self, is_diffusing):
        if is_diffusing:
            self.model = self.model.cuda()
            self.control_model = self.control_model.cuda()
            self.image_control_model = self.image_control_model.cuda()
            self.first_stage_model = self.first_stage_model.cpu()
            self.cond_stage_model = self.cond_stage_model.cpu()
        else:
            self.model = self.model.cpu()
            self.control_model = self.control_model.cpu()
            self.image_control_model = self.image_control_model.cpu()
            self.first_stage_model = self.first_stage_model.cuda()
            self.cond_stage_model = self.cond_stage_model.cuda()

    def p_losses(self, x_start, cond, t, noise=None):

        cond_image = {}
        cond_image["c_crossattn"] = [cond["c_crossattn"][0]]
        cond_image["c_concat"] = [cond["c_concat_mask"][0]]
        cond_image["c_concat_image"] = [cond["c_concat_image"][0]]

        weights_ones = torch.ones_like(t).to(x_start.device)

        # Loss weights — set via model attributes from training script presets
        w_mask  = getattr(self, 'loss_weight_mask', 1.0)
        w_image = getattr(self, 'loss_weight_image', 0.0)
        w_dist  = getattr(self, 'loss_weight_distill', 0.0)

        # Loss warmup: gradually ramp image/distill losses to avoid gradient
        # competition during early training when mask CN is establishing baseline
        warmup_img = getattr(self, 'loss_warmup_image', 0)
        warmup_dst = getattr(self, 'loss_warmup_distill', 0)
        step = self.global_step
        if warmup_img > 0 and step < warmup_img:
            w_image *= step / warmup_img
        if warmup_dst > 0 and step < warmup_dst:
            w_dist *= step / warmup_dst

        weights_mask = w_mask * weights_ones             # Loss 0: mask decoder denoising
        weights_image = w_image * weights_ones            # Loss 1: image decoder denoising
        weights_mask_2_image = w_dist * weights_ones      # Loss 2: anatomy-aware distillation

        B, C, H, W = x_start.shape
        weights = cond["c_concat_mask"][0]
        weights = F.interpolate(weights, size=(H, W), mode='nearest')
        weights = weights.mean(dim=1, keepdim=True)
        _weights = weights.sum([-1, -2]) / (weights.shape[-1] * weights.shape[-2])
        weights_polyp = weights * (1 - _weights).unsqueeze(-1).unsqueeze(-1)
        weights_background = (1 - weights) * _weights.unsqueeze(-1).unsqueeze(-1)
        weights = weights_polyp + weights_background

        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output = self.apply_model(x_noisy, t, cond_image)

        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        elif self.parameterization == "v":
            target = self.get_v(x_start, noise, t)
        else:
            raise NotImplementedError()

        loss_mask_raw = self.get_loss(model_output[0], target, mean=False).mean([1, 2, 3])
        loss_simple = weights_mask * loss_mask_raw
        logger.debug("loss_simple_mask: %s", loss_simple.mean())

        if weights_image.all():
            loss_image_raw = self.get_loss(model_output[1], target, mean=False).mean([1, 2, 3])
            logger.debug("loss_simple_image: %s", loss_image_raw.mean())
            loss_simple = loss_simple + weights_image * loss_image_raw

        if weights_mask_2_image.all():
            loss_distill_raw = (weights * self.get_loss(model_output[0], model_output[1].detach(), mean=False)).mean([1, 2, 3])
            logger.debug("loss_simple_mask_2_image: %s", loss_distill_raw.mean())
            loss_simple = loss_simple + weights_mask_2_image * loss_distill_raw

        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})

        # Log individual loss components for analysis
        if self.training:
            loss_dict[f'{prefix}/loss_mask'] = loss_mask_raw.mean()
            if weights_image.all():
                loss_dict[f'{prefix}/loss_image'] = loss_image_raw.mean()
                loss_dict[f'{prefix}/loss_w_image'] = w_image  # effective weight after warmup
            if weights_mask_2_image.all():
                loss_dict[f'{prefix}/loss_distill'] = loss_distill_raw.mean()
                loss_dict[f'{prefix}/loss_w_distill'] = w_dist  # effective weight after warmup

        logvar_t = self.logvar[t].to(self.device)
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = loss_simple

        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)
        loss_dict.update({f'{prefix}/loss': loss})

        return loss, loss_dict