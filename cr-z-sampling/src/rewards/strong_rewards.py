"""Stronger training-free Reward Models for Conditional Reflection Z-Sampling:
  1. BLIPImageRewardScorer (BLIP ViT-L + BERT Cross-Attention, ImageReward-v1.0):
     Cross-attention between every text token and spatial visual patch overcomes CLIP's
     bag-of-words blindness on multi-object, spatial position, counting, and color attribution.
  2. PickScoreRewardScorer (CLIP-ViT-H/14 fine-tuned on 500k human preferences, PickScore_v1):
     Strong human-preference alignment scorer.

Both operate directly on GPU RGB tensors `(B, 3, H, W)` in `[0, 1]` with cached prompt encoding
and batched evaluation of `(x0_hat_std, x0_hat_zig)` for minimal step overhead.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple, Union

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.env_setup import CACHE_ROOT, patch_transformers_for_imagereward
from src.pipelines.z_sampling_sdxl import ReflectionContext, ReflectionDecision
from src.rewards.decoders import FullSDXLVAEDecoder, TAESDXLDecoder

_NORM_MEAN = (0.48145466, 0.4578275, 0.40821073)
_NORM_STD = (0.26862954, 0.26130258, 0.27577711)


class BLIPImageRewardScorer:
    """GPU-native batched wrapper around ImageReward-v1.0 (BLIP Cross-Attention)."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda",
        download_root: Union[str, Path] = CACHE_ROOT / "imagereward",
    ) -> None:
        patch_transformers_for_imagereward()
        import ImageReward as RM

        self.device = torch.device(device)
        download_root = Path(download_root)
        download_root.mkdir(parents=True, exist_ok=True)
        self.model = RM.load("ImageReward-v1.0", device=str(self.device), download_root=str(download_root))
        self.model.eval()

        self._mean = torch.tensor(_NORM_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_NORM_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._tok_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _tokenize_cached(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self._tok_cache:
            tok = self.model.blip.tokenizer(
                prompt, padding="max_length", truncation=True, max_length=35, return_tensors="pt"
            ).to(self.device)
            if len(self._tok_cache) > 512:
                self._tok_cache.clear()
            self._tok_cache[prompt] = (tok.input_ids, tok.attention_mask)
        return self._tok_cache[prompt]

    @torch.no_grad()
    def score_batch(self, images_01: torch.Tensor, prompt: str) -> torch.Tensor:
        """Score RGB tensor `(B, 3, H, W)` in `[0, 1]`, returning `(B,)` float32 rewards."""
        b = images_01.shape[0]
        x = F.interpolate(images_01.float(), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        x = (x.clamp(0.0, 1.0) - self._mean) / self._std

        input_ids, attn_mask = self._tokenize_cached(prompt)
        input_ids = input_ids.expand(b, -1)
        attn_mask = attn_mask.expand(b, -1)

        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            image_embeds = self.model.blip.visual_encoder(x)
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
            text_output = self.model.blip.text_encoder(
                input_ids,
                attention_mask=attn_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            txt_features = text_output.last_hidden_state[:, 0, :].float()
            rewards = self.model.mlp(txt_features)
            rewards = (rewards - self.model.mean) / self.model.std
        return rewards.squeeze(-1).float()


class PickScoreRewardScorer:
    """GPU-native batched wrapper around PickScore_v1 (CLIP-ViT-H/14 human preference model)."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda",
        model_id: str = "yuvalkirstain/PickScore_v1",
        tokenizer_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        local_files_only: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_id, local_files_only=local_files_only).eval().to(self.device)

        self._mean = torch.tensor(_NORM_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_NORM_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._text_cache: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _encode_text_cached(self, prompt: str) -> torch.Tensor:
        if prompt not in self._text_cache:
            tok = self.tokenizer(
                prompt, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                txt_emb = self.model.get_text_features(**tok)
            txt_emb = F.normalize(txt_emb.float(), dim=-1)
            if len(self._text_cache) > 512:
                self._text_cache.clear()
            self._text_cache[prompt] = txt_emb
        return self._text_cache[prompt]

    @torch.no_grad()
    def score_batch(self, images_01: torch.Tensor, prompt: str) -> torch.Tensor:
        """Score RGB tensor `(B, 3, H, W)` in `[0, 1]`, returning `(B,)` PickScore values."""
        x = F.interpolate(images_01.float(), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        x = (x.clamp(0.0, 1.0) - self._mean) / self._std

        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            img_emb = self.model.get_image_features(pixel_values=x)
        img_emb = F.normalize(img_emb.float(), dim=-1)
        txt_emb = self._encode_text_cached(prompt)
        scale = self.model.logit_scale.exp().float()
        scores = scale * (img_emb @ txt_emb.T).squeeze(-1)
        return scores.float()


class StrongConditionalReflectionHook:
    """Conditional Reflection Hook backed by BLIP-ImageReward or PickScore."""

    def __init__(
        self,
        scorer: Union[BLIPImageRewardScorer, PickScoreRewardScorer],
        decoder: Union[TAESDXLDecoder, FullSDXLVAEDecoder],
        scorer_name: str,
        margin: float = 0.0,
        warmup_steps: int = 0,
    ) -> None:
        self.scorer = scorer
        self.decoder = decoder
        self.scorer_name = scorer_name
        self.margin = float(margin)
        self.warmup_steps = int(warmup_steps)

    @torch.no_grad()
    def __call__(self, ctx: ReflectionContext) -> ReflectionDecision:
        t0 = time.perf_counter()

        pair_latents = torch.cat([ctx.x0_hat_std, ctx.x0_hat_zig], dim=0)
        pair_rgb = self.decoder.decode_to_01(pair_latents)
        scores = self.scorer.score_batch(pair_rgb, ctx.prompt)

        score_std = float(scores[0].item())
        score_zig = float(scores[1].item())

        in_warmup = ctx.step_index < self.warmup_steps
        accept = True if in_warmup else ((score_zig - score_std) > self.margin)
        eval_ms = (time.perf_counter() - t0) * 1000.0

        return ReflectionDecision(
            accept=accept,
            score_std=score_std,
            score_zig=score_zig,
            extra={
                "scorer": self.scorer_name,
                "in_warmup": in_warmup,
                "eval_ms": round(eval_ms, 2),
            },
        )
