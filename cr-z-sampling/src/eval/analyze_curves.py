#!/usr/bin/env python3
"""Analyze Conditional Reflection Z-Sampling (CR-Z-Sampling) step logs and evaluation scores.

Generates publication-quality figures:
  1. Acceptance Rate vs Timestep curve p_accept(t) (with 95% Wilson/SE band & stage shading)
  2. Stratified Acceptance Rate curves: Simple vs Complex Prompts (e.g., GenEval categories)
  3. Stepwise Reward Delta decomposition: Accepted Gain vs Prevented Negative Loss
  4. Qualitative comparison grid (Standard vs Z-Sampling vs CR-Z-Sampling)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_step_logs(jsonl_path: Path) -> List[dict]:
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def compute_acceptance_curve(records: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-step acceptance rate, standard error, mean accepted delta, and mean rejected delta.

    Returns arrays indexed by step_index `0..L-1` (0 = earliest high-noise step t=T, L-1 = final reflection step):
        steps, accept_rate, accept_se, mean_pos_delta, mean_neg_delta
    """
    if not records:
        raise ValueError("No records to analyze.")

    num_steps = len(records[0]["steps"])
    acc_mat = np.zeros((len(records), num_steps), dtype=np.float64)
    delta_mat = np.zeros((len(records), num_steps), dtype=np.float64)

    for r_i, rec in enumerate(records):
        for s in rec["steps"]:
            si = int(s["step_index"])
            if si < num_steps:
                acc_mat[r_i, si] = 1.0 if s["accepted"] else 0.0
                delta_mat[r_i, si] = float(s.get("delta_score", 0.0) or 0.0)

    steps = np.arange(num_steps)
    accept_rate = acc_mat.mean(axis=0)
    accept_se = acc_mat.std(axis=0, ddof=1) / np.sqrt(max(len(records), 1))

    mean_pos = np.zeros(num_steps)
    mean_neg = np.zeros(num_steps)
    for si in range(num_steps):
        pos_vals = delta_mat[:, si][acc_mat[:, si] > 0.5]
        neg_vals = delta_mat[:, si][acc_mat[:, si] <= 0.5]
        mean_pos[si] = float(pos_vals.mean()) if len(pos_vals) > 0 else 0.0
        mean_neg[si] = float(neg_vals.mean()) if len(neg_vals) > 0 else 0.0

    return steps, accept_rate, accept_se, mean_pos, mean_neg


def _smooth(y: np.ndarray, window: int = 3) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    pad = window // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(y_pad, kernel, mode="valid")[: len(y)]


def plot_acceptance_curves(
    mode_to_records: Dict[str, List[dict]],
    save_path: Path,
    title: str = "Conditional Reflection Acceptance Rate Across Denoising Timesteps",
) -> Dict[str, dict]:
    """Plot acceptance rate vs normalized denoising progress (Early Noise -> Late Detail)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)

    # Background stage shading
    ax.axvspan(0.0, 0.30, color="#fdebd0", alpha=0.35, label="_nolegend_")
    ax.axvspan(0.30, 0.70, color="#d6eaf8", alpha=0.30, label="_nolegend_")
    ax.axvspan(0.70, 1.00, color="#e8f8f5", alpha=0.35, label="_nolegend_")

    ax.text(0.15, 98.0, "Early Stage\n(Layout & Semantics)", ha="center", va="top", fontsize=9.5, color="#7e5109", fontweight="bold")
    ax.text(0.50, 98.0, "Mid Stage\n(Structure & Attributes)", ha="center", va="top", fontsize=9.5, color="#1b4f72", fontweight="bold")
    ax.text(0.85, 98.0, "Late Stage\n(Fine Texture & Detail)", ha="center", va="top", fontsize=9.5, color="#117864", fontweight="bold")

    palette = ["#c0392b", "#2471a3", "#1e8449", "#8e44ad", "#d35400"]
    stats_out: Dict[str, dict] = {}

    for idx, (label, records) in enumerate(mode_to_records.items()):
        steps, acc, se, mean_pos, mean_neg = compute_acceptance_curve(records)
        x = (steps + 1) / (len(steps) + 1)
        color = palette[idx % len(palette)]

        acc_smooth = _smooth(acc, window=3)
        ax.plot(x, acc * 100.0, color=color, alpha=0.28, linewidth=1.1)
        ax.plot(x, acc_smooth * 100.0, color=color, linewidth=2.4, label=f"{label} (avg {acc.mean()*100:.1f}%)")
        ax.fill_between(x, np.clip((acc - 1.96 * se) * 100.0, 0, 100), np.clip((acc + 1.96 * se) * 100.0, 0, 100), color=color, alpha=0.14)

        n = len(acc)
        e_end = int(0.30 * n)
        m_end = int(0.70 * n)
        stats_out[label] = {
            "num_prompts": len(records),
            "overall_accept_rate": round(float(acc.mean() * 100.0), 2),
            "early_0_30_pct": round(float(acc[:e_end].mean() * 100.0), 2),
            "mid_30_70_pct": round(float(acc[e_end:m_end].mean() * 100.0), 2),
            "late_70_100_pct": round(float(acc[m_end:].mean() * 100.0), 2),
        }

    ax.axhline(50.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("Denoising Progress  (0.0 = Pure Noise $t=T$  →  1.0 = Clean Image $t=0$)", fontsize=11)
    ax.set_ylabel("Reflection Acceptance Rate (%)", fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    return stats_out


def plot_reward_delta_decomposition(
    records: List[dict],
    save_path: Path,
    title: str = "Stepwise Reward Gain (Accepted) vs Prevented Degradation (Rejected)",
) -> None:
    """Plot positive delta on accepted steps and negative delta avoided on rejected steps."""
    plt.style.use("seaborn-v0_8-whitegrid")
    steps, acc, _, mean_pos, mean_neg = compute_acceptance_curve(records)
    x = (steps + 1) / (len(steps) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True, dpi=180, gridspec_kw={"height_ratios": [1.1, 1.0]})

    # Top: acceptance rate
    ax1.bar(x, acc * 100.0, width=0.016, color="#2e86c1", alpha=0.75, label="Acceptance Rate (%)")
    ax1.plot(x, _smooth(acc * 100.0, 5), color="#1b4f72", linewidth=2.2, label="Smoothed Trend")
    ax1.axhline(50.0, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Acceptance Rate (%)", fontsize=10.5)
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9)

    # Bottom: accepted gain vs prevented negative loss
    ax2.bar(x, mean_pos, width=0.016, color="#27ae60", alpha=0.80, label="Accepted Steps: Mean +ΔR (Gain Kept)")
    ax2.bar(x, mean_neg, width=0.016, color="#e74c3c", alpha=0.80, label="Rejected Steps: Mean −ΔR (Loss Prevented)")
    ax2.axhline(0.0, color="#2c3e50", linewidth=1.0)
    ax2.set_xlabel("Denoising Progress  (0.0 = $t=T$  →  1.0 = $t=0$)", fontsize=10.5)
    ax2.set_ylabel("Mean Step Reward Change ΔR", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=9)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_stratified_geneval_acceptance(
    records: List[dict],
    save_path: Path,
    title: str = "Reflection Acceptance Rate: Simple vs Complex Compositional Prompts (GenEval)",
) -> Dict[str, dict]:
    """Group GenEval step logs into Simple (single_object, colors) vs Complex (two_object, position, counting, color_attr)."""
    groups = {
        "Simple (Single Object)": [r for r in records if r.get("category") == "single_object"],
        "Multi-Object (Two Object)": [r for r in records if r.get("category") == "two_object"],
        "Spatial Relation (Position)": [r for r in records if r.get("category") == "position"],
        "Counting": [r for r in records if r.get("category") == "counting"],
        "Color Attribution": [r for r in records if r.get("category") == "color_attr"],
    }
    non_empty = {k: v for k, v in groups.items() if len(v) > 0}
    return plot_acceptance_curves(non_empty, save_path, title=title)


def make_comparison_grid(
    rows: List[Tuple[str, List[Tuple[str, Path]]]],
    save_path: Path,
    thumb_size: int = 384,
) -> None:
    """Create a labeled side-by-side image comparison grid.
    `rows`: list of `(prompt_caption, [(col_label, img_path), ...])`.
    """
    if not rows:
        return
    n_rows = len(rows)
    n_cols = len(rows[0][1])
    pad = 12
    header_h = 40
    caption_h = 34

    w = pad + n_cols * (thumb_size + pad)
    h = pad + header_h + n_rows * (thumb_size + caption_h + pad)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Column headers
    for c_i, (col_label, _) in enumerate(rows[0][1]):
        x = pad + c_i * (thumb_size + pad) + 6
        draw.text((x, pad + 8), col_label, fill=(20, 20, 20))

    for r_i, (caption, cols) in enumerate(rows):
        y_top = pad + header_h + r_i * (thumb_size + caption_h + pad)
        draw.text((pad + 4, y_top + 4), caption[:125], fill=(40, 40, 40))
        y_img = y_top + caption_h
        for c_i, (_, img_path) in enumerate(cols):
            x = pad + c_i * (thumb_size + pad)
            img = Image.open(img_path).convert("RGB").resize((thumb_size, thumb_size), Image.BICUBIC)
            canvas.paste(img, (x, y_img))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 acceptance-rate and reward analysis plots")
    parser.add_argument("--out_dir", type=str, required=True, help="Benchmark output directory containing step_logs_*.jsonl")
    parser.add_argument("--modes", type=str, required=True, help="Comma-separated CR modes to plot")
    parser.add_argument("--fig_dir", type=str, required=True)
    parser.add_argument("--stratify_geneval", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    mode_records: Dict[str, List[dict]] = {}
    for m in modes:
        p = out_dir / f"step_logs_{m}.jsonl"
        if p.exists():
            mode_records[m] = load_step_logs(p)

    stats = plot_acceptance_curves(mode_records, fig_dir / "acceptance_rate_vs_timestep.png")
    print("[Analysis] Stage Acceptance Stats:", json.dumps(stats, indent=2))

    first_mode = modes[0]
    if first_mode in mode_records:
        plot_reward_delta_decomposition(
            mode_records[first_mode],
            fig_dir / f"reward_delta_{first_mode}.png",
            title=f"Stepwise Reward Gain vs Prevented Degradation ({first_mode})",
        )
        if args.stratify_geneval:
            strat_stats = plot_stratified_geneval_acceptance(
                mode_records[first_mode],
                fig_dir / f"acceptance_stratified_geneval_{first_mode}.png",
            )
            stats["geneval_stratified"] = strat_stats
            print("[Analysis] GenEval Stratified Stats:", json.dumps(strat_stats, indent=2))

    with (fig_dir / "acceptance_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
