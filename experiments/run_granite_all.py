"""
One-command standalone runner for the IBM Granite-4.2-3B (Aug 2026) study.

Runs Steps 1–3 sequentially in a single Python process (sharing the loaded
teacher model and datasets in memory, just like a persistent Colab notebook),
and copies the resulting JSON files into `results/`.

Requirements:
  - A CUDA GPU with >= 16 GB VRAM (tested on Google Colab NVIDIA L4 24 GB).
  - ~35–45 minutes total wall-clock time on an L4 (or ~15 min on A100/H100).

Usage:
  uv run python experiments/run_granite_all.py
"""

from __future__ import annotations
import os
import runpy
import shutil


def main() -> None:
    os.makedirs("/content", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Share globals across the three stage scripts so the teacher model and
    # Hugging Face datasets are loaded once and reused cleanly across stages.
    shared_globals: dict = {}
    for script in [
        "experiments/colab_step1_teacher.py",
        "experiments/colab_step2_profile.py",
        "experiments/colab_step3_compress_and_bench.py",
    ]:
        print(f"\n{'='*72}\n[run_granite_all] Executing {script}\n{'='*72}", flush=True)
        shared_globals = runpy.run_path(script, init_globals=shared_globals)

    for fname in ["granite_profile.json", "granite_results.json"]:
        src = os.path.join("/content", fname)
        dst = os.path.join("results", fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"[run_granite_all] Copied {src} -> {dst}")


if __name__ == "__main__":
    main()
