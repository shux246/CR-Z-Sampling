"""Modular SDXL pipeline supporting Standard DDIM, Z-Sampling, Resampling,
and extensible step-level reflection hooks (for Phase 2 CR-Z-Sampling).

Faithfully aligned with the official ICLR 2025 implementation
(`Zigzag-Diffusion-Sampling/utils/pipeline_stable_diffusion_xl.py`) while
compatible with modern `diffusers >= 0.30`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from diffusers import DDIMInverseScheduler, DDIMScheduler, StableDiffusionXLPipeline
from PIL import Image


@dataclass
class ReflectionContext:
    """Data exposed to a conditional-reflection decision hook at step `i`."""

    step_index: int
    total_steps: int
    timestep: torch.Tensor
    prompt: str
    latents_std: torch.Tensor
    latents_zig: torch.Tensor
    x0_hat_std: torch.Tensor
    x0_hat_zig: torch.Tensor


@dataclass
class ReflectionDecision:
    """Output of a conditional-reflection hook."""

    accept: bool
    score_std: Optional[float] = None
    score_zig: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationOutput:
    """Structured output returned by `ZSamplingSDXLRunner.generate`."""

    image: Image.Image
    mode: str
    prompt: str
    seed: int
    elapsed_sec: float
    nfe: int
    step_logs: List[Dict[str, Any]] = field(default_factory=list)


ReflectionHook = Callable[[ReflectionContext], ReflectionDecision]


def create_init_latents(
    seed: int,
    height: int = 1024,
    width: int = 1024,
    num_channels: int = 4,
    vae_scale_factor: int = 8,
    dtype: torch.dtype = torch.float16,
    device: Union[str, torch.device] = "cuda",
) -> torch.Tensor:
    """Create deterministic initial Gaussian latent matching official `infer.py`."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shape = (1, num_channels, height // vae_scale_factor, width // vae_scale_factor)
    latents = torch.randn(shape, generator=generator, dtype=dtype).to(device)
    return latents


class ZSamplingSDXLRunner:
    """Wrapper around `StableDiffusionXLPipeline` implementing:
    - `standard`: Standard DDIM sampling
    - `z_sampling`: Faithful ICLR 2025 Zigzag Diffusion Sampling (Algorithm 1)
    - `resampling`: RePaint-style stochastic resampling baseline
    - `conditional_z_sampling`: Z-Sampling with pluggable `reflection_hook`
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        variant: Optional[str] = "fp16",
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "local_files_only": local_files_only,
        }
        if variant is not None:
            load_kwargs["variant"] = variant

        try:
            self.pipe = StableDiffusionXLPipeline.from_pretrained(model_id, **load_kwargs)
        except Exception:
            load_kwargs.pop("variant", None)
            self.pipe = StableDiffusionXLPipeline.from_pretrained(model_id, **load_kwargs)

        # Ensure deterministic DDIM forward and inverse schedulers with identical noise schedule
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.inv_scheduler = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def _predict_noise(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        prompt_embeds: torch.Tensor,
        added_cond_kwargs: Dict[str, torch.Tensor],
        guidance_scale: float,
        uncond_only_shortcut: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        """Compute CFG noise prediction and return `(noise_pred, unet_evals)`.

        Matches official `utils/pipeline_stable_diffusion_xl.py`:
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        """
        if uncond_only_shortcut and guidance_scale == 0.0:
            # Exact algebra: when guidance_scale == 0.0, CFG reduces strictly to uncond branch.
            latent_input = self.pipe.scheduler.scale_model_input(latents, timestep)
            uncond_embeds = prompt_embeds[:1]
            uncond_cond = {k: v[:1] for k, v in added_cond_kwargs.items()}
            noise_pred_uncond = self.pipe.unet(
                latent_input,
                timestep,
                encoder_hidden_states=uncond_embeds,
                added_cond_kwargs=uncond_cond,
                return_dict=False,
            )[0]
            return noise_pred_uncond, 1

        latent_input = torch.cat([latents] * 2, dim=0)
        latent_input = self.pipe.scheduler.scale_model_input(latent_input, timestep)
        noise_pred = self.pipe.unet(
            latent_input,
            timestep,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        return noise_pred, 2

    @torch.no_grad()
    def _decode_latents(self, latents: torch.Tensor) -> Image.Image:
        """Decode SDXL latent tensor into PIL Image (handling fp16 VAE upcast safely)."""
        needs_upcasting = self.pipe.vae.dtype == torch.float16 and self.pipe.vae.config.force_upcast
        if needs_upcasting:
            self.pipe.vae.to(dtype=torch.float32)
            latents = latents.to(torch.float32)

        image = self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor, return_dict=False)[0]

        if needs_upcasting:
            self.pipe.vae.to(dtype=torch.float16)

        image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
        return image

    @torch.no_grad()
    def _prepare_conditioning(
        self,
        prompt: str,
        negative_prompt: Optional[str],
        height: int,
        width: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = self.pipe.encode_prompt(
            prompt=prompt,
            prompt_2=None,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=negative_prompt,
            negative_prompt_2=None,
        )

        text_encoder_projection_dim = (
            self.pipe.text_encoder_2.config.projection_dim
            if self.pipe.text_encoder_2 is not None
            else int(pooled_prompt_embeds.shape[-1])
        )
        add_time_ids = self.pipe._get_add_time_ids(
            (height, width),
            (0, 0),
            (height, width),
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        ).to(self.device)

        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0).to(self.device)
        add_text_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0).to(self.device)
        add_time_ids = torch.cat([add_time_ids, add_time_ids], dim=0).to(self.device)

        added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
        return prompt_embeds, added_cond_kwargs

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        mode: str = "z_sampling",
        seed: int = 42,
        num_inference_steps: int = 50,
        gamma_1: float = 5.5,
        gamma_2: float = 0.0,
        lambda_step: Optional[int] = None,
        t_max: int = 1,
        height: int = 1024,
        width: int = 1024,
        negative_prompt: Optional[str] = None,
        init_latents: Optional[torch.Tensor] = None,
        reflection_hook: Optional[ReflectionHook] = None,
        uncond_only_shortcut: bool = False,
    ) -> GenerationOutput:
        """Run diffusion sampling under `standard`, `z_sampling`, `resampling`,
        or `conditional_z_sampling`.
        """
        valid_modes = {"standard", "z_sampling", "resampling", "conditional_z_sampling"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {sorted(valid_modes)}.")

        start_time = time.perf_counter()

        # 1. Text & micro-conditioning
        prompt_embeds, added_cond_kwargs = self._prepare_conditioning(
            prompt=prompt, negative_prompt=negative_prompt, height=height, width=width
        )

        # 2. Prepare deterministic timesteps
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        self.inv_scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps

        if lambda_step is None:
            lambda_step = len(timesteps) - 1
        if lambda_step >= len(timesteps):
            raise ValueError(f"lambda_step ({lambda_step}) must be < num_inference_steps ({len(timesteps)})")

        # 3. Prepare initial latent x_T
        if init_latents is None:
            latents = create_init_latents(
                seed=seed,
                height=height,
                width=width,
                num_channels=self.pipe.unet.config.in_channels,
                vae_scale_factor=self.pipe.vae_scale_factor,
                dtype=prompt_embeds.dtype,
                device=self.device,
            )
        else:
            latents = init_latents.clone().to(device=self.device, dtype=prompt_embeds.dtype)

        latents = latents * self.pipe.scheduler.init_noise_sigma

        # Resampling RNG (only used for `resampling` baseline)
        resample_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003)

        total_nfe = 0
        step_logs: List[Dict[str, Any]] = []

        # 4. Main denoising loop
        for i, t in enumerate(timesteps):
            # --- Standard denoising step: x_t -> x_{t-1}^std ---
            noise_pred_std, nfe = self._predict_noise(
                latents, t, prompt_embeds, added_cond_kwargs, guidance_scale=gamma_1
            )
            total_nfe += nfe

            step_out_std = self.pipe.scheduler.step(noise_pred_std, t, latents, return_dict=True)
            latents_std = step_out_std.prev_sample
            x0_hat_std = step_out_std.pred_original_sample

            next_latents = latents_std

            if mode == "resampling" and i < lambda_step:
                # RePaint-style stochastic forward step x_{t-1} -> x_t + re-denoise
                alpha_t = self.pipe.scheduler.alphas_cumprod[int(t.item())].to(latents.device, dtype=latents.dtype)
                t_prev = timesteps[i + 1]
                alpha_prev = self.pipe.scheduler.alphas_cumprod[int(t_prev.item())].to(
                    latents.device, dtype=latents.dtype
                )
                ratio = alpha_t / alpha_prev
                eps = torch.randn(latents_std.shape, generator=resample_gen, dtype=latents.dtype).to(self.device)
                noised_latents = torch.sqrt(ratio) * latents_std + torch.sqrt(torch.clamp(1.0 - ratio, min=0.0)) * eps

                noise_pred_re, nfe = self._predict_noise(
                    noised_latents, t, prompt_embeds, added_cond_kwargs, guidance_scale=gamma_1
                )
                total_nfe += nfe
                next_latents = self.pipe.scheduler.step(noise_pred_re, t, noised_latents, return_dict=True).prev_sample

            elif mode in {"z_sampling", "conditional_z_sampling"} and i < lambda_step:
                cur_next = latents_std
                cur_x0_hat = x0_hat_std

                for _round in range(t_max):
                    # --- Zag (DDIM Inversion): x_{t-1} -> x_tilde_t with gamma_2 ---
                    noise_pred_inv, nfe = self._predict_noise(
                        cur_next,
                        t,
                        prompt_embeds,
                        added_cond_kwargs,
                        guidance_scale=gamma_2,
                        uncond_only_shortcut=uncond_only_shortcut,
                    )
                    total_nfe += nfe

                    # Note: In diffusers >= 0.25, DDIMInverseScheduler.step(eps, t, x_{t-1})
                    # computes source timestep = t - step_ratio (alpha_{t-1}) and target = t (alpha_t),
                    # exactly inverting DDIMScheduler.step(eps, t, x_t) back to timestep t.
                    inv_latents = self.inv_scheduler.step(
                        noise_pred_inv, t, cur_next, return_dict=True
                    ).prev_sample

                    # --- Zig (Re-denoising): x_tilde_t -> x_{t-1}^zig with gamma_1 ---
                    noise_pred_zig, nfe = self._predict_noise(
                        inv_latents, t, prompt_embeds, added_cond_kwargs, guidance_scale=gamma_1
                    )
                    total_nfe += nfe

                    step_out_zig = self.pipe.scheduler.step(noise_pred_zig, t, inv_latents, return_dict=True)
                    latents_zig = step_out_zig.prev_sample
                    x0_hat_zig = step_out_zig.pred_original_sample

                    if mode == "conditional_z_sampling" and reflection_hook is not None:
                        ctx = ReflectionContext(
                            step_index=i,
                            total_steps=len(timesteps),
                            timestep=t,
                            prompt=prompt,
                            latents_std=cur_next,
                            latents_zig=latents_zig,
                            x0_hat_std=cur_x0_hat,
                            x0_hat_zig=x0_hat_zig,
                        )
                        decision = reflection_hook(ctx)
                        step_logs.append(
                            {
                                "step_index": i,
                                "round": _round,
                                "timestep": int(t.item()),
                                "accepted": bool(decision.accept),
                                "score_std": decision.score_std,
                                "score_zig": decision.score_zig,
                                "delta_score": (
                                    None
                                    if (decision.score_std is None or decision.score_zig is None)
                                    else float(decision.score_zig - decision.score_std)
                                ),
                                **decision.extra,
                            }
                        )
                        if decision.accept:
                            cur_next = latents_zig
                            cur_x0_hat = x0_hat_zig
                        else:
                            # Reject reflection and fall back to standard denoising trajectory
                            break
                    else:
                        cur_next = latents_zig
                        cur_x0_hat = x0_hat_zig

                next_latents = cur_next

            latents = next_latents

        # 5. Decode final latent to PIL image
        image = self._decode_latents(latents)
        elapsed = time.perf_counter() - start_time

        return GenerationOutput(
            image=image,
            mode=mode,
            prompt=prompt,
            seed=seed,
            elapsed_sec=elapsed,
            nfe=total_nfe,
            step_logs=step_logs,
        )
