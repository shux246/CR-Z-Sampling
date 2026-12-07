#!/usr/bin/env python3
"""Multi-GPU resumable benchmark runner for Phase 2:
Standard vs Z-Sampling vs Conditional Reflection Z-Sampling (CR-Z-Sampling).

Saves both generated images and rich per-step reflection logs (`step_logs_<mode>.jsonl`)
for acceptance-rate curve and reward-trajectory analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from src.rewards.decoders import FullSDXLVAEDecoder, TAESDXLDecoder
from src.rewards.lightweight_reward import ConditionalReflectionHook, LightweightCLIPAestheticScorer
from src.rewards.strong_rewards import (
    BLIPImageRewardScorer,
    PickScoreRewardScorer,
    StrongConditionalReflectionHook,
)


# Predefined CR-Z-Sampling variant specs:
# mode_name -> (reward_type, aes_weight, margin, warmup_steps, decoder_type)
CR_VARIANT_SPECS: Dict[str, Tuple[str, float, float, int, str]] = {
    "cr_clip": ("clip", 0.0, 0.0, 0, "taesdxl"),
    "cr_aes": ("aes", 1.0, 0.0, 0, "taesdxl"),
    "cr_clip_aes": ("clip_aes", 0.25, 0.0, 0, "taesdxl"),
    "cr_clip_w15": ("clip", 0.0, 0.0, 15, "taesdxl"),
    "cr_clip_aes_w15": ("clip_aes", 0.25, 0.0, 15, "taesdxl"),
    "cr_clip_aes_w10_tol": ("clip_aes", 0.25, -0.001, 10, "taesdxl"),
    "cr_clip_aes_vae": ("clip_aes", 0.25, 0.0, 0, "vae"),
    # Upgraded stronger reward models
    "cr_blip": ("blip_ir", 0.0, 0.0, 0, "taesdxl"),
    "cr_blip_w15": ("blip_ir", 0.0, 0.0, 15, "taesdxl"),
    "cr_pick": ("pickscore", 0.0, 0.0, 0, "taesdxl"),
    "cr_pick_w15": ("pickscore", 0.0, 0.0, 15, "taesdxl"),
}


def load_stratified_geneval(per_cat: int = 30) -> List[PromptItem]:
    """Select an evenly stratified subset of GenEval prompts across all 6 categories."""
    all_items = load_benchmark_prompts("geneval")
    by_cat: Dict[str, List[PromptItem]] = {}
    for item in all_items:
        by_cat.setdefault(item.category, []).append(item)

    selected: List[PromptItem] = []
    for cat in ["single_object", "two_object", "counting", "colors", "position", "color_attr"]:
        selected.extend(by_cat.get(cat, [])[:per_cat])
    # Re-index sequentially for clean file naming while preserving original idx in meta
    out: List[PromptItem] = []
    for new_idx, item in enumerate(selected):
        meta = dict(item.meta) if item.meta else {}
        meta["orig_idx"] = item.idx
        out.append(PromptItem(idx=new_idx, prompt=item.prompt, category=item.category, meta=meta))
    return out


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
    needs_cr = any(m in CR_VARIANT_SPECS for m in modes)

    scorer: Optional[LightweightCLIPAestheticScorer] = None
    blip_scorer: Optional[BLIPImageRewardScorer] = None
    pick_scorer: Optional[PickScoreRewardScorer] = None
    tae_decoder: Optional[TAESDXLDecoder] = None
    vae_decoder: Optional[FullSDXLVAEDecoder] = None
    hooks: Dict[str, object] = {}

    if needs_cr:
        cr_modes = [m for m in modes if m in CR_VARIANT_SPECS]
        if any(CR_VARIANT_SPECS[m][0] in {"clip", "aes", "clip_aes"} for m in cr_modes):
            scorer = LightweightCLIPAestheticScorer(device=device)
        if any(CR_VARIANT_SPECS[m][0] == "blip_ir" for m in cr_modes):
            blip_scorer = BLIPImageRewardScorer(device=device)
        if any(CR_VARIANT_SPECS[m][0] == "pickscore" for m in cr_modes):
            pick_scorer = PickScoreRewardScorer(device=device, local_files_only=args.local_files_only)

        if any(CR_VARIANT_SPECS[m][4] == "taesdxl" for m in cr_modes):
            tae_decoder = TAESDXLDecoder(device=device, dtype=torch.float16, local_files_only=args.local_files_only)
        if any(CR_VARIANT_SPECS[m][4] == "vae" for m in cr_modes):
            vae_decoder = FullSDXLVAEDecoder(runner.pipe.vae)

        for m in cr_modes:
            r_type, aes_w, margin, warmup, dec_type = CR_VARIANT_SPECS[m]
            dec = tae_decoder if dec_type == "taesdxl" else vae_decoder
            if r_type in {"clip", "aes", "clip_aes"}:
                hooks[m] = ConditionalReflectionHook(
                    scorer=scorer,
                    decoder=dec,
                    reward_type=r_type,
                    aes_weight=aes_w,
                    margin=margin,
                    warmup_steps=warmup,
                )
            elif r_type == "blip_ir":
                hooks[m] = StrongConditionalReflectionHook(
                    scorer=blip_scorer,
                    decoder=dec,
                    scorer_name="blip_ir",
                    margin=margin,
                    warmup_steps=warmup,
                )
            elif r_type == "pickscore":
                hooks[m] = StrongConditionalReflectionHook(
                    scorer=pick_scorer,
                    decoder=dec,
                    scorer_name="pickscore",
                    margin=margin,
                    warmup_steps=warmup,
                )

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

            is_cr = mode in CR_VARIANT_SPECS
            pipe_mode = "conditional_z_sampling" if is_cr else mode
            hook = hooks.get(mode)

            res = runner.generate(
                prompt=item.prompt,
                mode=pipe_mode,
                seed=item_seed,
                num_inference_steps=args.infer_step,
                gamma_1=args.gamma_1,
                gamma_2=args.gamma_2,
                lambda_step=args.lambda_step,
                t_max=args.t_max,
                height=args.image_size,
                width=args.image_size,
                init_latents=init_latents,
                reflection_hook=hook,
            )
            res.image.save(img_path)

            accept_rate = None
            if res.step_logs:
                accept_rate = float(sum(1 for s in res.step_logs if s["accepted"]) / len(res.step_logs))
                log_file = out_dir / f"step_logs_{mode}_rank{rank}.jsonl"
                with log_file.open("a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "idx": item.idx,
                                "prompt": item.prompt,
                                "category": item.category,
                                "mode": mode,
                                "accept_rate": accept_rate,
                                "steps": res.step_logs,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            record = {
                "idx": item.idx,
                "prompt": item.prompt,
                "category": item.category,
                "mode": mode,
                "seed": item_seed,
                "image_path": str(img_path),
                "elapsed_sec": round(res.elapsed_sec, 3),
                "nfe": res.nfe,
                "accept_rate": None if accept_rate is None else round(accept_rate, 4),
            }
            with meta_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _spawn_entry(
    rank: int,
    gpu_ids: List[int],
    shards: List[List[PromptItem]],
    args: argparse.Namespace,
    out_dir: Path,
) -> None:
    _worker(rank, gpu_ids[rank], shards[rank], args, out_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 2 CR-Z-Sampling benchmark")
    parser.add_argument(
        "--dataset",
        type=str,
        default="pickapic",
        choices=["demo", "pickapic", "drawbench", "geneval", "geneval_stratified", "custom"],
    )
    parser.add_argument("--prompts_file", type=str, default=None, help="JSONL file when --dataset custom")
    parser.add_argument("--per_cat", type=int, default=30, help="Prompts per category for geneval_stratified")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--indices", type=str, default=None, help="Optional comma-separated prompt indices to run")
    parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--variant", type=str, default="fp16")
    parser.add_argument(
        "--modes",
        type=str,
        default="standard,z_sampling,cr_blip",
        help="Comma-separated modes (standard, z_sampling, cr_blip, cr_blip_w15, cr_pick, cr_clip, cr_aes, cr_clip_aes)",
    )
    parser.add_argument("--gamma_1", type=float, default=5.5)
    parser.add_argument("--gamma_2", type=float, default=0.0)
    parser.add_argument("--infer_step", type=int, default=50)
    parser.add_argument("--lambda_step", type=int, default=49)
    parser.add_argument("--t_max", type=int, default=1)
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per_prompt_seed", action="store_true")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--local_files_only", action="store_true", help="Load cached weights strictly offline")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "geneval_stratified":
        prompts = load_stratified_geneval(per_cat=args.per_cat)
    elif args.dataset == "custom":
        from src.data.prompts import load_prompts_jsonl
        prompts = load_prompts_jsonl(args.prompts_file)
    else:
        prompts = load_benchmark_prompts(args.dataset, limit=args.limit)

    if args.indices:
        keep = {int(x.strip()) for x in args.indices.split(",") if x.strip()}
        prompts = [p for p in prompts if p.idx in keep]

    print(f"[CR-Benchmark] dataset={args.dataset}, num_prompts={len(prompts)}, modes={args.modes}, gpus={args.gpus}")

    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    if not (out_dir / "prompts.jsonl").exists() or args.overwrite:
        with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
            for item in prompts:
                f.write(
                    json.dumps(
                        {"idx": item.idx, "prompt": item.prompt, "category": item.category, "meta": item.meta},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if len(gpu_ids) == 1:
        _worker(0, gpu_ids[0], prompts, args, out_dir)
    else:
        shards = [prompts[i :: len(gpu_ids)] for i in range(len(gpu_ids))]
        mp.spawn(_spawn_entry, args=(gpu_ids, shards, args, out_dir), nprocs=len(gpu_ids), join=True)

    # Merge per-rank step logs into unified step_logs_<mode>.jsonl for clean downstream analysis
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        rank_files = sorted(out_dir.glob(f"step_logs_{mode}_rank*.jsonl"))
        if rank_files:
            merged = {}
            for rf in rank_files:
                with rf.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            merged[int(rec["idx"])] = rec
            merged_path = out_dir / f"step_logs_{mode}.jsonl"
            with merged_path.open("w", encoding="utf-8") as out_f:
                for idx in sorted(merged.keys()):
                    out_f.write(json.dumps(merged[idx], ensure_ascii=False) + "\n")
            print(f"[CR-Benchmark] Merged {len(merged)} step logs -> {merged_path}")

    print(f"[CR-Benchmark] Finished! Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
