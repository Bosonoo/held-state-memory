"""One-command frozen runner for the v2 hardened benchmark suite (Bosonoo/held-state-memory).

Usage:
    python run_v2_frozen.py --model-dir "$LFM3_MODEL_DIR"

Runs the complete frozen v2 evaluation ONCE in strict order:
  1. Verifies the git working tree is clean (unless --allow-dirty is explicitly passed).
  2. Trains 3 independent seeds (42, 43, 44) with --arch pointer --steps 400 (selecting best ckpt on DEV ONLY).
  3. Runs paired baselines (floor, rolling_notes_16/64/128, full_transcript_ceiling) on ALL 5 tasks (n=200).
  4. Runs held-out test eval for seeds 42, 43, 44 on the exact same n=200 paired episodes.
  5. Aggregates 3 seeds + baselines with per-seed mean [min, max], Wilson CIs, and 10k paired bootstrap.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(cmd: list[str], env: dict[str, str]):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.call(cmd, cwd=HERE, env=env)
    dt = time.perf_counter() - t0
    if rc != 0:
        raise SystemExit(f"Command failed (exit {rc}) after {dt:.1f}s: {' '.join(cmd)}")
    print(f"<<< Finished in {dt:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=os.environ.get("LFM3_MODEL_DIR"), required=False)
    ap.add_argument("--arch", choices=("pointer", "linear"), default="pointer")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if not args.model_dir:
        raise SystemExit("Provide --model-dir or set LFM3_MODEL_DIR.")

    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE, text=True).strip()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"Refusing to run frozen test on dirty working tree (commit first or pass --allow-dirty):\n{dirty}")

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["LFM3_MODEL_DIR"] = str(args.model_dir)
    py = sys.executable
    bench = str(HERE / "benchmark_hardened.py")

    t_all = time.perf_counter()
    if not args.skip_train:
        for s in args.seeds:
            _run([py, bench, "train", "--arch", args.arch, "--seed", str(s), "--steps", str(args.steps), "--model-dir", str(args.model_dir)], env)

    if not args.skip_baselines:
        _run([py, bench, "baselines", "--n", str(args.n), "--model-dir", str(args.model_dir)], env)

    for s in args.seeds:
        w = str(HERE / "parts" / f"hardened_v2_s{s}.safetensors")
        _run([py, bench, "eval", "--weights", w, "--seed-tag", f"s{s}", "--arch", args.arch, "--n", str(args.n), "--model-dir", str(args.model_dir)], env)

    _run([py, bench, "aggregate"], env)
    print(f"\n=== ALL FROZEN V2 RUNS COMPLETE in {(time.perf_counter() - t_all)/60:.1f} min ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
