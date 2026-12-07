"""Configure all model/dataset caches inside the workspace so offline and sandboxed
runs work seamlessly without touching home-directory caches.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / "data" / "cache"


def configure_workspace_caches() -> Path:
    hf_home = CACHE_ROOT / "huggingface"
    torch_home = CACHE_ROOT / "torch"
    xdg_cache = CACHE_ROOT / "xdg"
    hps_root = CACHE_ROOT / "hpsv2"

    for p in (hf_home, torch_home, xdg_cache, hps_root):
        p.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))
    os.environ.setdefault("HPS_ROOT", str(hps_root))
    return CACHE_ROOT


def patch_transformers_for_imagereward() -> None:
    """Restore moved helper symbols on `transformers.modeling_utils` for ImageReward BLIP compatibility."""
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu

    for name in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(mu, name) and hasattr(pu, name):
            setattr(mu, name, getattr(pu, name))

