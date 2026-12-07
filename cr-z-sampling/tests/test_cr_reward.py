"""Integration & latency sanity tests for CR-Z-Sampling reward gating components."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch
from PIL import Image

from src.env_setup import PROJECT_ROOT, configure_workspace_caches

configure_workspace_caches()

from src.eval.metrics import BenchmarkEvaluator
from src.rewards.decoders import TAESDXLDecoder
from src.rewards.strong_rewards import BLIPImageRewardScorer


def _load_or_create_test_image() -> Image.Image:
    """Use a real generated SDXL image if present locally, else synthesize a clean RGB image."""
    candidate = PROJECT_ROOT / "outputs" / "phase1_demo_sdxl" / "z_sampling" / "0000.png"
    if candidate.exists():
        return Image.open(candidate).convert("RGB")
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for scorer latency/parity test")
def test_blip_imagereward_scorer_parity_and_speed():
    """Verify GPU-native batched BLIP-ImageReward matches reference ImageReward and stays lightweight."""
    device = "cuda:0"
    scorer = BLIPImageRewardScorer(device=device)
    tae = TAESDXLDecoder(device=device, dtype=torch.float16, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))

    pil_img = _load_or_create_test_image()
    prompt = "A Man on a Bicycle, MineScaft Style"
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    tensor_01 = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    gpu_score = float(scorer.score_batch(tensor_01, prompt)[0].item())
    ref_eval = BenchmarkEvaluator(device=device, metrics=["imagereward"])
    ref_score = ref_eval.score_imagereward(pil_img, prompt)

    assert abs(gpu_score - ref_score) < 0.05, f"BLIP-IR parity mismatch: GPU={gpu_score:.4f} vs PIL={ref_score:.4f}"

    # Latency benchmark for batch=2 (x0_hat_std, x0_hat_zig)
    z = torch.randn(2, 4, 128, 128, device=device, dtype=torch.float16)
    for _ in range(3):
        rgb = tae.decode_to_01(z)
        scorer.score_batch(rgb, prompt)
    torch.cuda.synchronize(device)

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        rgb = tae.decode_to_01(z)
        scorer.score_batch(rgb, prompt)
    torch.cuda.synchronize(device)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"\n[Speed] TAESDXL(B=2) + BLIP-ImageReward = {avg_ms:.2f} ms/step (~{avg_ms * 49 / 1000:.2f}s / 50-step image)")
    assert avg_ms < 250.0, f"Unexpectedly slow: {avg_ms:.2f} ms/step"
