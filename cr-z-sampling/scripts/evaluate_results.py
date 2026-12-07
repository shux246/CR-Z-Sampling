#!/usr/bin/env python3
"""Evaluate generated images on HPS v2, Aesthetic Score, PickScore, and ImageReward,
plus pairwise Winning Rates against Standard Sampling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import configure_workspace_caches
configure_workspace_caches()

from src.eval.metrics import BenchmarkEvaluator, compute_winning_rates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Z-Sampling & CR-Z-Sampling outputs")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--modes", type=str, default="standard,z_sampling,cr_blip")
    parser.add_argument("--baseline", type=str, default="standard")
    parser.add_argument("--metrics", type=str, default="hpsv2,aes,pickscore,imagereward")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--local_files_only", action="store_true", help="Run strictly offline using cached weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.local_files_only:
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    out_dir = Path(args.out_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]

    prompts_path = out_dir / "prompts.jsonl"
    prompts: List[dict] = []
    with prompts_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))

    evaluator = BenchmarkEvaluator(device=args.device, metrics=metrics)

    all_scores: Dict[str, Dict[int, Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, float]] = {}

    for mode in modes:
        mode_scores: Dict[int, Dict[str, float]] = {}
        for item in tqdm(prompts, desc=f"Eval {mode}"):
            idx = int(item["idx"])
            img_path = out_dir / mode / f"{idx:04d}.png"
            if not img_path.exists():
                continue
            mode_scores[idx] = evaluator.evaluate_sample(img_path, item["prompt"])

        all_scores[mode] = mode_scores
        summary[mode] = {}
        for k in metrics:
            vals = [v[k] for v in mode_scores.values() if k in v]
            summary[mode][k] = float(np.mean(vals)) if vals else float("nan")
        summary[mode]["count"] = len(mode_scores)

        with (out_dir / f"scores_{mode}.json").open("w", encoding="utf-8") as f:
            json.dump(mode_scores, f, indent=2)

    win_rates: Dict[str, Dict[str, float]] = {}
    if args.baseline in all_scores:
        for mode in modes:
            if mode == args.baseline:
                continue
            win_rates[f"{mode}_vs_{args.baseline}"] = compute_winning_rates(
                all_scores[mode], all_scores[args.baseline], metric_keys=metrics
            )

    report = {"summary": summary, "winning_rates": win_rates}
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Quantitative Evaluation Summary ===")
    header = "| Method | N | " + " | ".join(m.upper() for m in metrics) + " |"
    sep = "| :--- | :---: | " + " | ".join(":---:" for _ in metrics) + " |"
    print(header)
    print(sep)
    for mode in modes:
        row = f"| {mode} | {summary[mode]['count']} | " + " | ".join(f"{summary[mode][m]:.2f}" for m in metrics) + " |"
        print(row)

    if win_rates:
        print("\n=== Pairwise Winning Rates (%) ===")
        for pair, rates in win_rates.items():
            line = ", ".join(f"{k.upper()}: {v:.1f}%" for k, v in rates.items())
            print(f"- {pair}: {line}")


if __name__ == "__main__":
    main()
