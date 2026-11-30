"""Standalone runner for the 28-layer Weight-Space Profiler (Calib + Dev only)."""

from __future__ import annotations
import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tasks import get_binding_splits
from src.profiler import profile_teacher_layers


def main():
    os.makedirs("results", exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id)
    teacher = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    calib, dev, _ = get_binding_splits(128, 128, 256, tokenizer=tok)
    prof = profile_teacher_layers(teacher, tok, [e.prompt for e in calib], dev, device=device)
    with open("results/layer_profile_dev.json", "w") as f:
        json.dump(prof, f, indent=2)
    print(f"Saved results/layer_profile_dev.json in {prof['profile_time_s']}s")


if __name__ == "__main__":
    main()
