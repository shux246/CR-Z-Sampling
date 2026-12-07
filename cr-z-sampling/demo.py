#!/usr/bin/env python3
"""Quick single-prompt comparison demo: Standard SDXL vs Z-Sampling vs CR-Z-Sampling (BLIP-IR).

Example:
    python demo.py \
        --prompt "An orange-furred squirrel holds a red apple in its paws and offers it to a blue-feathered bird that is perched on a branch next to the squirrel." \
        --seed 42 \
        --out_dir outputs/demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.env_setup import configure_workspace_caches

configure_workspace_caches()

from src.pipelines.z_sampling_sdxl import ZSamplingSDXLRunner, create_init_latents
from src.rewards.decoders import TAESDXLDecoder
from src.rewards.strong_rewards import BLIPImageRewardScorer, StrongConditionalReflectionHook


def make_grid(images: list[Image.Image], gap: int = 16) -> Image.Image:
    w, h = images[0].size
    canvas = Image.new("RGB", (len(images) * w + (len(images) - 1) * gap, h), (255, 255, 255))
    for i, img in enumerate(images):
        canvas.paste(img, (i * (w + gap), 0))
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Standard vs Z-Sampling vs CR-Z-Sampling (BLIP-IR) on one prompt.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="An orange-furred squirrel holds a red apple in its paws and offers it to a blue-feathered bird that is perched on a branch next to the squirrel.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--gamma_1", type=float, default=5.5)
    parser.add_argument("--gamma_2", type=float, default=0.0)
    parser.add_argument("--lambda_step", type=int, default=49)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--out_dir", type=str, default="outputs/demo")
    parser.add_argument("--local_files_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = ZSamplingSDXLRunner(
        model_id=args.model_id,
        device=args.device,
        dtype=torch.float16,
        variant="fp16",
        local_files_only=args.local_files_only,
    )
    init_latents = create_init_latents(
        seed=args.seed, height=args.size, width=args.size, dtype=torch.float16, device=args.device
    )

    print(f"[1/3] Running Standard SDXL (steps={args.steps}, gamma_1={args.gamma_1})...")
    res_std = runner.generate(
        prompt=args.prompt,
        mode="standard",
        seed=args.seed,
        num_inference_steps=args.steps,
        gamma_1=args.gamma_1,
        height=args.size,
        width=args.size,
        init_latents=init_latents,
    )
    res_std.image.save(out_dir / "standard.png")

    print(f"[2/3] Running Z-Sampling (gamma_1={args.gamma_1}, gamma_2={args.gamma_2}, lambda={args.lambda_step})...")
    res_zs = runner.generate(
        prompt=args.prompt,
        mode="z_sampling",
        seed=args.seed,
        num_inference_steps=args.steps,
        gamma_1=args.gamma_1,
        gamma_2=args.gamma_2,
        lambda_step=args.lambda_step,
        height=args.size,
        width=args.size,
        init_latents=init_latents,
    )
    res_zs.image.save(out_dir / "z_sampling.png")

    print("[3/3] Running CR-Z-Sampling (BLIP-ImageReward gating + TAESDXL)...")
    scorer = BLIPImageRewardScorer(device=args.device)
    decoder = TAESDXLDecoder(device=args.device, dtype=torch.float16, local_files_only=args.local_files_only)
    hook = StrongConditionalReflectionHook(scorer=scorer, decoder=decoder, scorer_name="blip_ir")
    res_cr = runner.generate(
        prompt=args.prompt,
        mode="conditional_z_sampling",
        seed=args.seed,
        num_inference_steps=args.steps,
        gamma_1=args.gamma_1,
        gamma_2=args.gamma_2,
        lambda_step=args.lambda_step,
        height=args.size,
        width=args.size,
        init_latents=init_latents,
        reflection_hook=hook,
    )
    res_cr.image.save(out_dir / "cr_z_blip.png")

    grid = make_grid([res_std.image, res_zs.image, res_cr.image])
    grid.save(out_dir / "comparison.png")

    accept_rate = sum(1 for r in res_cr.step_records if r.get("accepted")) / max(len(res_cr.step_records), 1)
    print("\n=== Done ===")
    print(f"Standard SDXL     : {res_std.elapsed_sec:.2f}s | NFE={res_std.nfe} -> {out_dir / 'standard.png'}")
    print(f"Z-Sampling        : {res_zs.elapsed_sec:.2f}s | NFE={res_zs.nfe} -> {out_dir / 'z_sampling.png'}")
    print(
        f"CR-Z (BLIP-IR)    : {res_cr.elapsed_sec:.2f}s | NFE={res_cr.nfe} | "
        f"AcceptRate={accept_rate * 100:.1f}% -> {out_dir / 'cr_z_blip.png'}"
    )
    print(f"Side-by-side grid : {out_dir / 'comparison.png'}")


if __name__ == "__main__":
    main()
