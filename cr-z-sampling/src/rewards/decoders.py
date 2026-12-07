"""Fast latent-to-RGB decoders for intermediate Tweedie x0_hat evaluation."""

from __future__ import annotations

from typing import Union

import torch
from diffusers import AutoencoderKL, AutoencoderTiny


class TAESDXLDecoder:
    """Ultra-fast Tiny AutoEncoder for SDXL (`madebyollin/taesdxl`).
    Decodes unit-variance SDXL diffusion latents directly to RGB in `[0, 1]`.
    """

    def __init__(
        self,
        model_id: str = "madebyollin/taesdxl",
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.float16,
        local_files_only: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = AutoencoderTiny.from_pretrained(
            model_id,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def decode_to_01(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents `(B, 4, H/8, W/8)` -> RGB tensor `(B, 3, H, W)` in `[0, 1]`."""
        x = latents.to(device=self.device, dtype=self.dtype)
        # AutoencoderTiny for SDXL expects unit-variance diffusion latents directly (scaling_factor=1.0)
        rgb = self.model.decode(x / self.model.config.scaling_factor, return_dict=False)[0]
        return (rgb.float() * 0.5 + 0.5).clamp(0.0, 1.0)


class FullSDXLVAEDecoder:
    """Wrapper around SDXL's full AutoencoderKL for TAESDXL vs Full-VAE ablation."""

    def __init__(self, vae: AutoencoderKL) -> None:
        self.vae = vae

    @torch.no_grad()
    def decode_to_01(self, latents: torch.Tensor) -> torch.Tensor:
        needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast
        x = latents
        if needs_upcasting:
            self.vae.to(dtype=torch.float32)
            x = x.to(torch.float32)
        rgb = self.vae.decode(x / self.vae.config.scaling_factor, return_dict=False)[0]
        if needs_upcasting:
            self.vae.to(dtype=torch.float16)
        return (rgb.float() * 0.5 + 0.5).clamp(0.0, 1.0)
