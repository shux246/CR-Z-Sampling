#!/usr/bin/env python3
"""Download and cache models, checkpoints, and benchmark prompt sets for Phase 1 reproduction."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import configure_workspace_caches
configure_workspace_caches()

from huggingface_hub import snapshot_download
from src.data.prompts import load_benchmark_prompts

AESTHETIC_URL = (
    "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
    "sac+logos+ava1-l14-linearMSE.pth"
)


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"[Skip] Already exists: {dst}")
        return
    print(f"[Download] {url} -> {dst}")
    urllib.request.urlretrieve(url, dst)
    print(f"[Done] {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="sdxl", help="Comma-separated: sdxl,dreamshaper,taesdxl")
    parser.add_argument("--datasets", type=str, default="pickapic,drawbench", help="Comma-separated prompt datasets")
    parser.add_argument("--download_eval", action="store_true", help="Pre-download PickScore / Aesthetic / HPSv2 / IR")
    args = parser.parse_args()

    model_map = {
        "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", ["*.fp16.safetensors", "*.json", "*.txt", "*.model", "*.merges", "*tokenizer*"]),
        "dreamshaper": ("lykon/dreamshaper-xl-v2-turbo", ["*.fp16.safetensors", "*.safetensors", "*.json", "*.txt", "*.model", "*.merges"]),
        "taesdxl": ("madebyollin/taesdxl", None),
    }

    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        repo_id, allow = model_map[key]
        print(f"[HF] Downloading {repo_id} ...")
        kwargs = {"repo_id": repo_id}
        if key == "sdxl":
            kwargs["allow_patterns"] = [
                "model_index.json",
                "scheduler/*",
                "tokenizer/*",
                "tokenizer_2/*",
                "text_encoder/config.json",
                "text_encoder/model.fp16.safetensors",
                "text_encoder_2/config.json",
                "text_encoder_2/model.fp16.safetensors",
                "unet/config.json",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.fp16.safetensors",
            ]
        snapshot_download(**kwargs)
        print(f"[HF] Ready: {repo_id}")

    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        print(f"[Dataset] Preparing {ds} ...")
        items = load_benchmark_prompts(ds)
        print(f"[Dataset] {ds}: {len(items)} prompts cached.")

    if args.download_eval:
        aes_path = PROJECT_ROOT / "data/checkpoints/sac+logos+ava1-l14-linearMSE.pth"
        download_file(AESTHETIC_URL, aes_path)

        print("[HF] Downloading PickScore_v1 and CLIP-ViT-H-14 processor ...")
        snapshot_download(repo_id="yuvalkirstain/PickScore_v1")
        snapshot_download(
            repo_id="laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
            allow_patterns=["*.json", "*.txt", "*.merges", "vocab*", "merges*", "tokenizer*", "preprocessor*"],
        )
        print("[OpenCLIP] Pre-caching ViT-L-14 (openai) for LAION Aesthetic ...")
        import open_clip
        open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device="cpu")

        print("[HPSv2] Pre-caching HPS v2.1 weights ...")
        from huggingface_hub import hf_hub_download
        hps_root = Path(os.environ["HPS_ROOT"])
        hf_hub_download(repo_id="xswu/HPSv2", filename="HPS_v2.1_compressed.pt", local_dir=str(hps_root))

        print("[ImageReward] Pre-caching ImageReward-v1.0 weights ...")
        from src.env_setup import patch_transformers_for_imagereward
        patch_transformers_for_imagereward()
        import ImageReward as RM
        ir_root = PROJECT_ROOT / "data/cache/imagereward"
        ir_root.mkdir(parents=True, exist_ok=True)
        RM.load("ImageReward-v1.0", device="cpu", download_root=str(ir_root))

        print("[Eval] All eval checkpoints ready.")


if __name__ == "__main__":
    main()
