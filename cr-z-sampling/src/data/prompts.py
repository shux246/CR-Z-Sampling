"""Prompt loaders matching Z-Sampling (ICLR 2025) Appendix A.1."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class PromptItem:
    idx: int
    prompt: str
    category: str = "general"
    meta: Optional[dict] = None


OFFICIAL_DEMO_PROMPTS = [
    PromptItem(idx=0, prompt="A Man on a Bicycle, MineScaft Style", category="style"),
    PromptItem(idx=1, prompt="A small yellow dog.", category="color"),
    PromptItem(idx=2, prompt="A Man on a Bicycle, in the style of Van Gogh's Starry Night.", category="style"),
]


def save_prompts_jsonl(items: List[PromptItem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def load_prompts_jsonl(path: str | Path) -> List[PromptItem]:
    items: List[PromptItem] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            items.append(
                PromptItem(
                    idx=int(d["idx"]),
                    prompt=str(d["prompt"]),
                    category=str(d.get("category", "general")),
                    meta=d.get("meta"),
                )
            )
    return items


from src.env_setup import PROJECT_ROOT


def load_benchmark_prompts(
    dataset_name: str,
    cache_dir: str | Path = PROJECT_ROOT / "data" / "prompts",
    limit: Optional[int] = None,
) -> List[PromptItem]:
    """Load prompts for `demo`, `pickapic`, `drawbench`, or `geneval`.
    Caches downloaded prompts as local JSONL for fast, offline-safe reuse.
    """
    name = dataset_name.lower()
    if name == "demo":
        items = OFFICIAL_DEMO_PROMPTS
        return items[:limit] if limit else items

    cache_path = Path(cache_dir) / f"{name}.jsonl"
    if cache_path.exists():
        items = load_prompts_jsonl(cache_path)
        return items[:limit] if limit else items

    from datasets import load_dataset

    items: List[PromptItem] = []
    if name == "pickapic":
        # Appendix A.1: Pick-a-Pic test set, first 100 unique prompts (streaming avoids downloading images)
        try:
            ds = load_dataset("pickapic-anonymous/pickapic_v1", split="test_unique", streaming=True)
        except Exception:
            ds = load_dataset("yuvalkirstain/PickaPic-selected-prompts", split="train", streaming=True)
        seen = set()
        for row in ds:
            p = str(row.get("caption", row.get("prompt", ""))).strip()
            if not p or p in seen:
                continue
            seen.add(p)
            items.append(PromptItem(idx=len(items), prompt=p, category="pickapic"))
            if len(items) >= 100:
                break
    elif name == "drawbench":
        # Appendix A.1: DrawBench (~200 prompts across 11 categories)
        try:
            ds = load_dataset("sayakpaul/drawbench", split="train")
        except Exception:
            ds = load_dataset("shunk031/DrawBench", split="test")
        for row in ds:
            p = str(row.get("Prompts", row.get("prompts", row.get("prompt", "")))).strip()
            cat = str(row.get("Category", row.get("category", "unknown")))
            if p:
                items.append(PromptItem(idx=len(items), prompt=p, category=cat))
    elif name == "geneval":
        # Official GenEval 553 prompts metadata jsonl
        import urllib.request

        url = "https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl"
        with urllib.request.urlopen(url) as resp:
            for line in resp.read().decode("utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                p = str(row.get("prompt", "")).strip()
                cat = str(row.get("tag", "unknown"))
                if p:
                    items.append(PromptItem(idx=len(items), prompt=p, category=cat, meta=row))
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    save_prompts_jsonl(items, cache_path)
    return items[:limit] if limit else items
