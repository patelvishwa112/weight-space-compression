"""
Fast, rigorous evaluation harness for weight-space compressed models.

Metrics logged for every model:
- acc_2way: P(logit_correct > logit_wrong)
- acc_top1_vocab: unrestricted full-vocabulary (151,936 tokens) exact top-1 accuracy
- valid_prob_mass: mean P(correct) + P(wrong) under full-vocab softmax (catches gibberish!)
- mean_margin: mean(logit_correct - logit_wrong)
- general_ppl: held-out general English perplexity
- params_total, params_non_emb, mlp_params
- throughput_tok_s: measured dense forward-pass throughput on device
"""

from __future__ import annotations
import math
import time
from typing import Dict, List, Any
import torch
import torch.nn.functional as F

from .tasks import BinaryChoiceExample


@torch.no_grad()
def evaluate_binary_choice(
    model: torch.nn.Module,
    tokenizer,
    examples: List[BinaryChoiceExample],
    device: str = "mps",
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    n_total = len(examples)
    n_2way = 0
    n_top1 = 0
    margins: List[float] = []
    valid_masses: List[float] = []

    for start in range(0, n_total, batch_size):
        batch = examples[start : start + batch_size]
        prompts = [ex.prompt for ex in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        out = model(**enc)
        # With left-padding, the final token is always index -1
        last_logits = out.logits[:, -1, :].float()  # [B, V]
        probs = F.softmax(last_logits, dim=-1)
        top1_ids = last_logits.argmax(dim=-1).tolist()

        for i, ex in enumerate(batch):
            c_id = tokenizer.encode(ex.correct, add_special_tokens=False)[0]
            w_id = tokenizer.encode(ex.wrong, add_special_tokens=False)[0]
            lc = last_logits[i, c_id].item()
            lw = last_logits[i, w_id].item()
            margins.append(lc - lw)
            if lc > lw:
                n_2way += 1
            if top1_ids[i] == c_id:
                n_top1 += 1
            valid_masses.append((probs[i, c_id] + probs[i, w_id]).item())

    return {
        "acc_2way": n_2way / n_total,
        "acc_top1_vocab": n_top1 / n_total,
        "valid_prob_mass": sum(valid_masses) / n_total,
        "mean_margin": sum(margins) / n_total,
    }


@torch.no_grad()
def evaluate_perplexity(
    model: torch.nn.Module,
    tokenizer,
    texts: List[str],
    device: str = "mps",
) -> float:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for text in texts:
        enc = tokenizer(text, return_tensors="pt").to(device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        out = model(input_ids=input_ids)
        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_tokens += targets.numel()
    avg_nll = total_nll / max(total_tokens, 1)
    return math.exp(min(avg_nll, 50.0))


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if "embed_tokens" in n)
    mlp = sum(p.numel() for n, p in model.named_parameters() if ".mlp." in n)
    return {
        "params_total": total,
        "params_emb": emb,
        "params_non_emb": total - emb,
        "params_mlp": mlp,
    }


@torch.no_grad()
def measure_throughput(
    model: torch.nn.Module,
    tokenizer,
    sample_prompts: List[str],
    device: str = "mps",
    n_runs: int = 5,
) -> float:
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    enc = tokenizer(sample_prompts[:8], return_tensors="pt", padding=True).to(device)
    n_tokens = int(enc["attention_mask"].sum().item())

    # Warmup
    _ = model(**enc)
    if device == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model(**enc)
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    return (n_tokens * n_runs) / max(elapsed, 1e-6)


def full_evaluate(
    model: torch.nn.Module,
    tokenizer,
    target_examples: List[BinaryChoiceExample],
    control_examples: List[BinaryChoiceExample],
    general_texts: List[str],
    device: str = "mps",
) -> Dict[str, Any]:
    target_res = evaluate_binary_choice(model, tokenizer, target_examples, device=device)
    ctrl_res = evaluate_binary_choice(model, tokenizer, control_examples, device=device)
    ppl = evaluate_perplexity(model, tokenizer, general_texts, device=device)
    pcounts = count_parameters(model)
    tok_s = measure_throughput(model, tokenizer, [e.prompt for e in target_examples[:8]], device=device)
    return {
        **pcounts,
        "target_acc_2way": target_res["acc_2way"],
        "target_acc_top1": target_res["acc_top1_vocab"],
        "target_valid_mass": target_res["valid_prob_mass"],
        "target_margin": target_res["mean_margin"],
        "ctrl_acc_2way": ctrl_res["acc_2way"],
        "ctrl_acc_top1": ctrl_res["acc_top1_vocab"],
        "ctrl_valid_mass": ctrl_res["valid_prob_mass"],
        "general_ppl": ppl,
        "throughput_tok_s": tok_s,
    }
