"""Training-free lightweight Reward Model (CLIP + LAION Aesthetic Predictor)
and Conditional Reflection Hook for CR-Z-Sampling.

Design highlights:
- Zero extra UNet forward passes: evaluates Tweedie x0_hat_std vs x0_hat_zig at the exact same timestep t.
- Batched GPU-native decoding (TAESDXL) & CLIP Vision preprocessing (no CPU/PIL roundtrip).
- Text embedding is cached per prompt (computed once per trajectory).
- Single CLIP ViT-L/14 vision forward pass yields BOTH CLIP alignment score and LAION Aesthetic score.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import open_clip
import torch
import torch.nn.functional as F

from src.env_setup import PROJECT_ROOT
from src.eval.metrics import AestheticMLP
from src.pipelines.z_sampling_sdxl import ReflectionContext, ReflectionDecision
from src.rewards.decoders import FullSDXLVAEDecoder, TAESDXLDecoder

# Standard OpenAI CLIP normalization constants
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class LightweightCLIPAestheticScorer:
    """Shared OpenCLIP ViT-L-14 + LAION Aesthetic MLP scorer operating on GPU RGB tensors in `[0, 1]`."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda",
        clip_arch: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        aesthetic_ckpt_path: Union[str, Path] = PROJECT_ROOT / "data" / "checkpoints" / "sac+logos+ava1-l14-linearMSE.pth",
    ) -> None:
        self.device = torch.device(device)
        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            clip_arch, pretrained=clip_pretrained, device=self.device
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer(clip_arch)

        ckpt_path = Path(aesthetic_ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Aesthetic checkpoint not found: {ckpt_path}")
        self.aes_mlp = AestheticMLP(768)
        self.aes_mlp.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
        self.aes_mlp.eval().to(self.device)

        self._mean = torch.tensor(_CLIP_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_CLIP_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._text_cache: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _encode_text_cached(self, prompt: str) -> torch.Tensor:
        if prompt not in self._text_cache:
            tokens = self.tokenizer([prompt]).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                txt_feat = self.clip_model.encode_text(tokens)
            txt_feat = F.normalize(txt_feat.float(), dim=-1)
            # Keep cache bounded
            if len(self._text_cache) > 512:
                self._text_cache.clear()
            self._text_cache[prompt] = txt_feat
        return self._text_cache[prompt]

    @torch.no_grad()
    def score_batch(self, images_01: torch.Tensor, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(clip_scores, aes_scores)` for RGB tensor `(B, 3, H, W)` in `[0, 1]`."""
        # Bicubic resize to 224x224 matching CLIP preprocessing (square input -> no center crop distortion)
        x = F.interpolate(images_01.float(), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        x = (x.clamp(0.0, 1.0) - self._mean) / self._std

        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            img_feat = self.clip_model.encode_image(x)
        img_feat = F.normalize(img_feat.float(), dim=-1)

        txt_feat = self._encode_text_cached(prompt)
        clip_scores = (img_feat @ txt_feat.T).squeeze(-1)  # (B,)
        aes_scores = self.aes_mlp(img_feat).squeeze(-1)  # (B,)
        return clip_scores, aes_scores


class ConditionalReflectionHook:
    """Step-level gating hook turning Z-Sampling into Conditional Reflection Z-Sampling (CR-Z-Sampling).

    At each reflection step `t`:
      1. Decode `[x0_hat_std, x0_hat_zig]` in a single batch via TAESDXL (or Full VAE).
      2. Score both via LightweightCLIPAestheticScorer.
      3. Accept reflection iff `score_zig - score_std > margin` (or during optional `warmup_steps`).
    """

    def __init__(
        self,
        scorer: LightweightCLIPAestheticScorer,
        decoder: Union[TAESDXLDecoder, FullSDXLVAEDecoder],
        reward_type: str = "clip_aes",
        aes_weight: float = 0.25,
        margin: float = 0.0,
        warmup_steps: int = 0,
    ) -> None:
        if reward_type not in {"clip", "aes", "clip_aes"}:
            raise ValueError(f"Unsupported reward_type: {reward_type}")
        self.scorer = scorer
        self.decoder = decoder
        self.reward_type = reward_type
        self.aes_weight = float(aes_weight)
        self.margin = float(margin)
        self.warmup_steps = int(warmup_steps)

    def _combine(self, clip_val: float, aes_val: float) -> float:
        if self.reward_type == "clip":
            return clip_val
        if self.reward_type == "aes":
            return aes_val
        # Scale AES (~[1, 10]) by 0.1 so its step delta matches CLIP cosine scale (~[0.2, 0.4])
        return (1.0 - self.aes_weight) * clip_val + self.aes_weight * (aes_val / 10.0)

    @torch.no_grad()
    def __call__(self, ctx: ReflectionContext) -> ReflectionDecision:
        t0 = time.perf_counter()

        pair_latents = torch.cat([ctx.x0_hat_std, ctx.x0_hat_zig], dim=0)
        pair_rgb = self.decoder.decode_to_01(pair_latents)
        clip_scores, aes_scores = self.scorer.score_batch(pair_rgb, ctx.prompt)

        clip_std, clip_zig = float(clip_scores[0].item()), float(clip_scores[1].item())
        aes_std, aes_zig = float(aes_scores[0].item()), float(aes_scores[1].item())

        score_std = self._combine(clip_std, aes_std)
        score_zig = self._combine(clip_zig, aes_zig)

        in_warmup = ctx.step_index < self.warmup_steps
        accept = True if in_warmup else ((score_zig - score_std) > self.margin)
        eval_ms = (time.perf_counter() - t0) * 1000.0

        return ReflectionDecision(
            accept=accept,
            score_std=score_std,
            score_zig=score_zig,
            extra={
                "clip_std": clip_std,
                "clip_zig": clip_zig,
                "delta_clip": clip_zig - clip_std,
                "aes_std": aes_std,
                "aes_zig": aes_zig,
                "delta_aes": aes_zig - aes_std,
                "in_warmup": in_warmup,
                "eval_ms": round(eval_ms, 2),
            },
        )
