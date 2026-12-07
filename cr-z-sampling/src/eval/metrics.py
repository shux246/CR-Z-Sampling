"""Unified evaluator for Z-Sampling reproduction metrics:
- HPS v2 (Wu et al., 2023) -> reported x100 as in Paper Table 1
- AES / LAION Aesthetic Predictor v2 (Schuhmann et al., 2022)
- PickScore (Kirstain et al., 2023)
- ImageReward (Xu et al., 2024) -> reported x100 as in Paper Table 1
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.env_setup import CACHE_ROOT, PROJECT_ROOT


class AestheticMLP(nn.Module):
    """Standard LAION Aesthetic Predictor v2 MLP head on CLIP ViT-L/14 embeddings."""

    def __init__(self, input_size: int = 768) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class BenchmarkEvaluator:
    """Lazy-loading evaluator for HPS v2, PickScore, Aesthetic Score, and ImageReward."""

    def __init__(
        self,
        device: str = "cuda",
        metrics: Optional[List[str]] = None,
        aesthetic_ckpt_path: str | Path = PROJECT_ROOT / "data" / "checkpoints" / "sac+logos+ava1-l14-linearMSE.pth",
    ) -> None:
        self.device = device
        self.metrics = metrics or ["hpsv2", "aes", "pickscore", "imagereward"]
        self.aesthetic_ckpt_path = Path(aesthetic_ckpt_path)

        self._pick_processor = None
        self._pick_model = None
        self._aes_clip = None
        self._aes_preprocess = None
        self._aes_mlp = None
        self._ir_model = None
        self._hps_model = None
        self._hps_preprocess = None
        self._hps_tokenizer = None

    def _ensure_hpsv2(self) -> None:
        if self._hps_model is not None:
            return
        import open_clip
        from huggingface_hub import hf_hub_download

        hps_root = Path(os.environ.get("HPS_ROOT", str(CACHE_ROOT / "hpsv2")))
        local_ckpt = hps_root / "HPS_v2.1_compressed.pt"
        if not local_ckpt.exists():
            local_ckpt = Path(hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt", local_dir=str(hps_root)))

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained=None, device=self.device
        )
        ckpt = torch.load(local_ckpt, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        model.eval().to(self.device)
        self._hps_model = model
        self._hps_preprocess = preprocess
        self._hps_tokenizer = open_clip.get_tokenizer("ViT-H-14")

    def _ensure_pickscore(self) -> None:
        if self._pick_model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        processor_name = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
        model_name = "yuvalkirstain/PickScore_v1"
        self._pick_processor = AutoProcessor.from_pretrained(processor_name)
        self._pick_model = AutoModel.from_pretrained(model_name).eval().to(self.device)

    def _ensure_aesthetic(self) -> None:
        if self._aes_mlp is not None:
            return
        import open_clip

        self._aes_clip, _, self._aes_preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=self.device
        )
        self._aes_clip.eval()

        if not self.aesthetic_ckpt_path.exists():
            raise FileNotFoundError(
                f"LAION Aesthetic checkpoint missing at {self.aesthetic_ckpt_path}. "
                "Download sac+logos+ava1-l14-linearMSE.pth first."
            )
        state = torch.load(self.aesthetic_ckpt_path, map_location="cpu")
        self._aes_mlp = AestheticMLP(768)
        self._aes_mlp.load_state_dict(state)
        self._aes_mlp.eval().to(self.device)

    def _ensure_imagereward(self) -> None:
        if self._ir_model is not None:
            return
        from src.env_setup import patch_transformers_for_imagereward

        patch_transformers_for_imagereward()
        import ImageReward as RM

        ir_root = CACHE_ROOT / "imagereward"
        ir_root.mkdir(parents=True, exist_ok=True)
        self._ir_model = RM.load("ImageReward-v1.0", device=self.device, download_root=str(ir_root))

    @torch.no_grad()
    def score_pickscore(self, image: Image.Image, prompt: str) -> float:
        self._ensure_pickscore()
        image_inputs = self._pick_processor(
            images=image, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        text_inputs = self._pick_processor(
            text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        image_embs = self._pick_model.get_image_features(**image_inputs)
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)
        text_embs = self._pick_model.get_text_features(**text_inputs)
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)
        score = self._pick_model.logit_scale.exp() * (text_embs @ image_embs.T)[0, 0]
        return float(score.item())

    @torch.no_grad()
    def score_aesthetic(self, image: Image.Image) -> float:
        self._ensure_aesthetic()
        inp = self._aes_preprocess(image).unsqueeze(0).to(self.device)
        feats = self._aes_clip.encode_image(inp)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        score = self._aes_mlp(feats.float())
        return float(score.item())

    @torch.no_grad()
    def score_imagereward(self, image: Image.Image, prompt: str) -> float:
        self._ensure_imagereward()
        return float(self._ir_model.score(prompt, image))

    @torch.no_grad()
    def score_hpsv2(self, image_path: str | Path, prompt: str) -> float:
        self._ensure_hpsv2()
        image = self._hps_preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)
        text = self._hps_tokenizer([prompt]).to(self.device)
        with torch.amp.autocast("cuda", enabled=str(self.device).startswith("cuda")):
            img_feat = self._hps_model.encode_image(image)
            txt_feat = self._hps_model.encode_text(text)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            score = (img_feat @ txt_feat.T)[0, 0]
        return float(score.item())

    def evaluate_sample(self, image_path: str | Path, prompt: str) -> Dict[str, float]:
        image = Image.open(image_path).convert("RGB")
        out: Dict[str, float] = {}
        if "hpsv2" in self.metrics:
            raw = self.score_hpsv2(image_path, prompt)
            out["hpsv2_raw"] = raw
            out["hpsv2"] = raw * 100.0  # Paper Table 1 convention
        if "aes" in self.metrics:
            out["aes"] = self.score_aesthetic(image)
        if "pickscore" in self.metrics:
            out["pickscore"] = self.score_pickscore(image, prompt)
        if "imagereward" in self.metrics:
            raw = self.score_imagereward(image, prompt)
            out["imagereward_raw"] = raw
            out["imagereward"] = raw * 100.0  # Paper Table 1 convention
        return out


def compute_winning_rates(
    method_scores: Dict[int, Dict[str, float]],
    baseline_scores: Dict[int, Dict[str, float]],
    metric_keys: List[str] = ("hpsv2", "aes", "pickscore", "imagereward"),
) -> Dict[str, float]:
    """Compute pairwise winning rate (%) of `method` over `baseline`."""
    common_ids = sorted(set(method_scores.keys()) & set(baseline_scores.keys()))
    rates: Dict[str, float] = {}
    for k in metric_keys:
        wins = 0
        total = 0
        for idx in common_ids:
            if k in method_scores[idx] and k in baseline_scores[idx]:
                total += 1
                if method_scores[idx][k] > baseline_scores[idx][k]:
                    wins += 1
        rates[k] = (100.0 * wins / total) if total > 0 else float("nan")
    return rates
