"""Standalone offline loader for Liquid AI's LFM3-Omni-2B (not included in this repo).

Resolves the local model directory in priority order:
  1. Explicit `model_dir` argument (or CLI `--model-dir`)
  2. `LFM3_MODEL_DIR` environment variable
  3. `./models/LFM3-Omni-2B` relative to this repository

Runs fully offline (`HF_HUB_OFFLINE=1`). Base weights are kept 100% frozen.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

HERE = Path(__file__).resolve().parent


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    candidates = []
    if model_dir:
        candidates.append(Path(model_dir))
    env_dir = os.environ.get("LFM3_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(HERE / "models" / "LFM3-Omni-2B")

    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "LFM3-Omni-2B checkpoint directory not found. Download LiquidAI/LFM3-Omni-2B separately "
        "and either set LFM3_MODEL_DIR=/path/to/LFM3-Omni-2B or pass --model-dir /path/to/LFM3-Omni-2B."
    )


class Lfm3:
    def __init__(self, model_dir: str | Path | None = None, device: str | None = None):
        import torch
        self.torch = torch
        self.model_dir = resolve_model_dir(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = self.processor = None
        self.load_seconds = 0.0

    def load(self) -> "Lfm3":
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        t0 = time.perf_counter()
        self.model = AutoModelForMultimodalLM.from_pretrained(
            self.model_dir, dtype=self.dtype, device_map=self.device, trust_remote_code=True
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - t0
        return self
