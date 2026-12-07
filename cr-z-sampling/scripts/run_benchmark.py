#!/usr/bin/env python3
"""Multi-GPU resumable benchmark runner for Phase 1 Z-Sampling reproduction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import configure_workspace_caches
configure_workspace_caches()

from src.data.prompts import PromptItem, load_benchmark_prompts
from src.pipelines.z_sampling_sdxl import ZSamplingSDXLRunner, create_init_latents


def _worker(
    rank: int,
    gpu_id: int,
    shard: List[PromptItem],
    args: argparse.Namespace,
    out_dir: Path,
) -> None:
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    runner = ZSamplingSDXLRunner(
        model_id=args.model_id,
        device=device,
        dtype=torch.float16,
        variant=args.variant if args.variant != "none" else None,
        local_files_only=args.local_files_only,
    )

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        (out_dir / m).mkdir(parents=True, exist_ok=True)

    meta_file = out_dir / f"meta_rank{rank}_gpu{gpu_id}.jsonl"
    pbar = tqdm(shard, desc=f"GPU {gpu_id}", position=rank, leave=True)

    for item in pbar:
        item_seed = args.seed + item.idx if args.per_prompt_seed else args.seed
        init_latents = create_init_latents(
            seed=item_seed,
            height=args.image_size,
            width=args.image_size,
            dtype=torch.float16,
            device=device,
        )

        for mode in modes:
            img_path = out_dir / mode / f"{item.idx:04d}.png"
            if img_path.exists() and not args.overwrite:
                continue

            res = runner.generate(
                prompt=item.prompt,
                mode=mode,
                seed=item_seed,
                num_inference_steps=args.infer_step,
                gamma_1=args.gamma_1,
                gamma_2=args.gamma_2,
                lambda_step=args.lambda_step,
                t_max=args.t_max,
                height=args.image_size,
                width=args.image_size,
                init_latents=init_latents,
                uncond_only_shortcut=args.uncond_shortcut,
            )
            res.image.save(img_path)

            record = {
                "idx": item.idx,
                "prompt": item.prompt,
                "category": item.category,
                "mode": mode,
                "seed": item_seed,
                "image_path": str(img_path),
                "elapsed_sec": round(res.elapsed_sec, 3),
                "nfe": res.nfe,
            }
            with meta_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Z-Sampling reproduction benchmark")
    parser.add_argument("--dataset", type=str, default="pickapic", choices=["demo", "pickapic", "drawbench", "geneval"])
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of prompts")
    parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--variant", type=str, default="fp16", help="fp16 or none")
    parser.add_argument("--modes", type=str, default="standard,z_sampling", help="Comma-separated modes")
    parser.add_argument("--gamma_1", type=float, default=5.5)
    parser.add_argument("--gamma_2", type=float, default=0.0)
    parser.add_argument("--infer_step", type=int, default=50)
    parser.add_argument("--lambda_step", type=int, default=49)
    parser.add_argument("--t_max", type=int, default=1)
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per_prompt_seed", action="store_true", help="Use seed + idx per prompt (default: fixed seed matching official infer.py)")
    parser.add_argument("--gpus", type=str, default="2,3,6", help="Comma-separated CUDA device IDs")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--uncond_shortcut", action="store_true", help="Use 1-batch uncond pass when gamma_2 == 0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_benchmark_prompts(args.dataset, limit=args.limit)
    print(f"[Benchmark] dataset={args.dataset}, num_prompts={len(prompts)}, model={args.model_id}, modes={args.modes}")

    # Save exact run config & prompt manifest
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for item in prompts:
            f.write(json.dumps({"idx": item.idx, "prompt": item.prompt, "category": item.category}, ensure_ascii=False) + "\n")

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if len(gpu_ids) == 1:
        _worker(0, gpu_ids[0], prompts, args, out_dir)
    else:
        shards = [prompts[i :: len(gpu_ids)] for i in range(len(gpu_ids))]
        mp.spawn(
            _spawn_entry,
            args=(gpu_ids, shards, args, out_dir),
            nprocs=len(gpu_ids),
            join=True,
        )
    print(f"[Benchmark] Finished! Outputs saved to {out_dir}")


def _spawn_entry(rank: int, gpu_ids: List[int], shards: List[List[PromptItem]], args: argparse.Namespace, out_dir: Path) -> None:
    _worker(rank, gpu_ids[rank], shards[rank], args, out_dir)


if __name__ == "__main__":
    main()
