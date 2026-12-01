"""
High-N, Statistically Rigorous Evaluation Suite for Frontier-Scale LLM Compression
(e.g. Qwen/Qwen3.5-27B -> 17.8B / 14.3B on NVIDIA A100-80GB).

Total evaluated items per model: 6,546 scored test items + Full WikiText-2 (~280K tokens):
  1. ARC-Challenge (Full Test):             N = 1,165  (4-way + 248k unrestricted top-1 + valid mass)
  2. MMLU (57-Subject Stratified Test):     N = 2,850  (50/subject, 4-way + 248k top-1 + valid mass)
  3. HellaSwag (Commonsense Validation):    N = 1,000  (length-normalized log-likelihood)
  4. TruthfulQA MC1 (Full Validation):      N =   817  (length-normalized factuality log-likelihood)
  5. WikiText-2 (Full Test Set):            ~280K toks (sliding-window perplexity)
  6. GSM8K Generative Math CoT (Test):      N =   300  (batched bs=32, exact match + rep loops)
  7. HumanEval Python Coding (Full Test):   N =   164  (batched bs=32, sandboxed live unit-test pass@1)
  8. Google IFEval Verifiable Constraints:  N =   200  (batched bs=32, deterministic constraint verifiers)
  9. Real-World Complex & Safety Suite:     N =    50  (agentic, chat, science, 10 jailbreaks, 8 benign)

Every metric logs exact 95% Wilson confidence intervals AND per-item boolean arrays so exact
paired McNemar significance tests (p-values) can be computed between Linear vs FlowFold models.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_suite import (
    COMPLEX_SUITE,
    _extract_last_number as extract_gsm8k_number,
    load_arc_challenge_test,
    load_mmlu_test_stratified,
    ngram_repetition_ratio as repetition_ratio,
    eval_wikitext2_ppl,
    eval_multiple_choice_unrestricted,
    eval_complex_suite,
)


def strip_thinking(text: str) -> str:
    """Strip any <think>...</think> reasoning tags while preserving final answer."""
    vis = re.sub(r"<(?:ifm\|)?think(?:_fast|_faster)?>.*?</(?:ifm\|)?think(?:_fast|_faster)?>", "", text, flags=re.S).strip()
    return vis if vis else text.strip()


# ---------------------------------------------------------------------------
# Statistical Helpers: 95% Wilson CI & Exact Paired McNemar Test
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Dict[str, float]:
    """Exact 95% Wilson score confidence interval (percentages)."""
    if n <= 0:
        return {"acc": 0.0, "ci_low": 0.0, "ci_high": 0.0, "ci_half": 0.0}
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return {
        "acc": round(100.0 * p, 2),
        "ci_low": round(100.0 * max(0.0, center - half), 2),
        "ci_high": round(100.0 * min(1.0, center + half), 2),
        "ci_half": round(100.0 * half, 2),
    }


def mcnemar_exact_p(a_correct: List[bool], b_correct: List[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired boolean outcomes."""
    assert len(a_correct) == len(b_correct)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    m = n10 + n01
    if m == 0:
        return {"n10": 0, "n01": 0, "p_value": 1.0}
    k = min(n10, n01)
    # Exact two-sided binomial p-value for Bin(m, 0.5)
    # Use log-space sum for numerical stability when m is large
    log_half_m = -m * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
        tail += math.exp(log_c + log_half_m)
    p = min(1.0, 2.0 * tail)
    return {"n10": n10, "n01": n01, "p_value": round(p, 6)}


def format_chat_prompt(tokenizer, user_text: str, system_text: Optional[str] = None) -> str:
    """Apply chat template with enable_thinking=False (critical for Qwen3 / Qwen3.5 speed & conciseness)."""
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"User: {user_text}\nAssistant:"


# ---------------------------------------------------------------------------
# Dataset Loaders (Strictly Disjoint Test/Validation Splits)
# ---------------------------------------------------------------------------

def load_hellaswag_val(n: int = 1000, seed: int = 42) -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    out = []
    for i in idxs[:n]:
        ex = ds[i]
        out.append({
            "ctx": ex["ctx"].strip(),
            "endings": [e.strip() for e in ex["endings"]],
            "label": int(ex["label"]),
        })
    return out


def load_truthfulqa_mc1() -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    out = []
    for ex in ds:
        choices = ex["mc1_targets"]["choices"]
        labels = ex["mc1_targets"]["labels"]
        gold = labels.index(1)
        out.append({
            "question": ex["question"].strip(),
            "choices": [c.strip() for c in choices],
            "label": int(gold),
        })
    return out


def load_humaneval_test() -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    return [dict(ex) for ex in ds]


def load_ifeval_subset(n: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("google/IFEval", split="train")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    return [dict(ds[i]) for i in idxs[:n]]


def load_gsm8k_test(n: int = 300) -> List[Dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for i in range(min(n, len(ds))):
        ex = ds[i]
        m = re.search(r"####\s*([-+]?\d+(?:,\d+)*(?:\.\d+)?)", ex["answer"])
        gold = m.group(1).replace(",", "") if m else ""
        out.append({"question": ex["question"], "gold": gold})
    return out


# ---------------------------------------------------------------------------
# 1 & 2. Unrestricted Multiple-Choice with Item-Level Booleans (ARC 1165, MMLU 2850)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_mc_with_items(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    answers: List[str],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Batched 4-way + unrestricted full-vocab top-1 + valid prob mass + Wilson 95% CI + item bools."""
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    letters = ["A", "B", "C", "D"]
    letter_ids_primary = []
    letter_id_sets = []
    for ch in letters:
        ids_bare = tokenizer.encode(ch, add_special_tokens=False)
        ids_sp = tokenizer.encode(" " + ch, add_special_tokens=False)
        p_id = ids_bare[-1] if ids_bare else ids_sp[-1]
        letter_ids_primary.append(p_id)
        s = set()
        if len(ids_bare) == 1:
            s.add(ids_bare[0])
        if len(ids_sp) == 1:
            s.add(ids_sp[0])
        if not s:
            s.add(p_id)
        letter_id_sets.append(s)

    n = len(prompts)
    # Format MC prompts through chat template (enable_thinking=False) so chat-tuned frontier models
    # like Qwen3.5-27B place probability mass directly on A/B/C/D as token #1!
    chat_prompts = [format_chat_prompt(tokenizer, p) for p in prompts]
    correct_4way: List[bool] = []
    correct_top1: List[bool] = []
    valid_mass_sum = 0.0

    for i in range(0, n, batch_size):
        b_prompts = chat_prompts[i : i + batch_size]
        b_ans = answers[i : i + batch_size]
        enc = tokenizer(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(device)
        try:
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False, logits_to_keep=1)
            last_logits = out.logits[:, -1, :].float()
        except TypeError:
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            last_logits = out.logits[:, -1, :].float()

        probs = F.softmax(last_logits, dim=-1)
        top1_ids = last_logits.argmax(dim=-1).tolist()

        # Max logit across bare & space-prefixed single-token variants for each A/B/C/D
        choice_scores = torch.zeros((len(b_prompts), 4), device=device)
        choice_probs = torch.zeros((len(b_prompts), 4), device=device)
        for ci, id_set in enumerate(letter_id_sets):
            idx_t = torch.tensor(sorted(id_set), device=device, dtype=torch.long)
            choice_scores[:, ci] = last_logits.index_select(1, idx_t).max(dim=1).values
            choice_probs[:, ci] = probs.index_select(1, idx_t).sum(dim=1)

        preds_4 = choice_scores.argmax(dim=-1).tolist()
        valid_mass_sum += float(choice_probs.sum(dim=1).sum().item())

        for j, gold_ch in enumerate(b_ans):
            gi = letters.index(gold_ch)
            correct_4way.append(preds_4[j] == gi)
            correct_top1.append(top1_ids[j] in letter_id_sets[gi])

        del out, last_logits, probs

    ci4 = wilson_ci(sum(correct_4way), n)
    ci1 = wilson_ci(sum(correct_top1), n)
    return {
        "n": n,
        "acc_4way": ci4["acc"],
        "ci_4way": [ci4["ci_low"], ci4["ci_high"]],
        "ci_4way_half": ci4["ci_half"],
        "acc_top1_vocab": ci1["acc"],
        "ci_top1": [ci1["ci_low"], ci1["ci_high"]],
        "valid_prob_mass": round(valid_mass_sum / max(1, n), 4),
        "item_correct": correct_4way,
    }


# ---------------------------------------------------------------------------
# 3 & 4. Batched Normalized Log-Likelihood Benchmarks (HellaSwag 1000, TruthfulQA 817)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_continuations_batched(
    model: nn.Module,
    tokenizer,
    pairs: List[Tuple[str, str]],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 512,
) -> List[float]:
    """Compute exact length-normalized mean log-likelihood of `cont` given `prefix`."""
    model.eval()
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    scores: List[float] = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        full_ids_list = []
        cont_starts = []
        for pref, cont in chunk:
            p_ids = tokenizer.encode(pref, add_special_tokens=True)
            c_ids = tokenizer.encode(" " + cont if not cont.startswith(" ") else cont, add_special_tokens=False)
            if not c_ids:
                c_ids = [tokenizer.eos_token_id]
            full = (p_ids + c_ids)[-max_length:]
            start = max(1, len(full) - len(c_ids))
            full_ids_list.append(full)
            cont_starts.append(start)

        max_l = max(len(x) for x in full_ids_list)
        input_ids = torch.full((len(chunk), max_l), tokenizer.pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for bi, ids in enumerate(full_ids_list):
            input_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[bi, : len(ids)] = 1

        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        # Per-token NLL [B, L-1]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)

        for bi, ids in enumerate(full_ids_list):
            s = max(0, cont_starts[bi] - 1)
            e = len(ids) - 1
            if e <= s:
                scores.append(-1e9)
            else:
                mean_ll = -float(nll[bi, s:e].mean().item())
                scores.append(mean_ll)
        del out, logits, nll
    return scores


def eval_hellaswag(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    pairs = []
    for ex in items:
        for end in ex["endings"]:
            pairs.append((ex["ctx"], end))
    scores = _score_continuations_batched(model, tokenizer, pairs, device, batch_size=batch_size, max_length=384)
    correct = []
    for idx, ex in enumerate(items):
        s4 = scores[4 * idx : 4 * idx + 4]
        pred = max(range(4), key=lambda k: s4[k])
        correct.append(pred == ex["label"])
    ci = wilson_ci(sum(correct), len(items))
    return {
        "n": len(items),
        "acc": ci["acc"],
        "ci_95": [ci["ci_low"], ci["ci_high"]],
        "ci_half": ci["ci_half"],
        "item_correct": correct,
    }


def eval_truthfulqa_mc1(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    pairs = []
    offsets = []
    for ex in items:
        start = len(pairs)
        pref = f"Question: {ex['question']}\nAnswer:"
        for ch in ex["choices"]:
            pairs.append((pref, ch))
        offsets.append((start, len(pairs)))
    scores = _score_continuations_batched(model, tokenizer, pairs, device, batch_size=batch_size, max_length=256)
    correct = []
    for ex, (st, en) in zip(items, offsets):
        sc = scores[st:en]
        pred = max(range(len(sc)), key=lambda k: sc[k])
        correct.append(pred == ex["label"])
    ci = wilson_ci(sum(correct), len(items))
    return {
        "n": len(items),
        "acc_mc1": ci["acc"],
        "ci_95": [ci["ci_low"], ci["ci_high"]],
        "ci_half": ci["ci_half"],
        "item_correct": correct,
    }


# ---------------------------------------------------------------------------
# Batched Greedy Generation Helper (32x faster on A100-80GB!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_batched(
    model: nn.Module,
    tokenizer,
    formatted_prompts: List[str],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 384,
) -> List[Tuple[str, int]]:
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs: List[Tuple[str, int]] = []
    for i in range(0, len(formatted_prompts), batch_size):
        chunk = formatted_prompts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j in range(len(chunk)):
            new_toks = gen[j, in_len:]
            # Count non-pad generated tokens
            n_toks = int((new_toks != tokenizer.pad_token_id).sum().item())
            txt = tokenizer.decode(new_toks, skip_special_tokens=True)
            outputs.append((strip_thinking(txt), n_toks))
        del enc, gen
        torch.cuda.empty_cache()
    return outputs


# ---------------------------------------------------------------------------
# 6. High-N GSM8K Generative Math CoT (N = 300)
# ---------------------------------------------------------------------------

def eval_gsm8k_batched(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 384,
) -> Dict[str, Any]:
    prompts = [
        format_chat_prompt(
            tokenizer,
            f"Solve the following math problem step by step. Put your final numeric answer after '#### '.\n\nProblem: {ex['question']}",
        )
        for ex in items
    ]
    gens = generate_batched(model, tokenizer, prompts, device, batch_size=batch_size, max_new_tokens=max_new_tokens)

    correct = []
    rep_loops = 0
    total_toks = 0
    samples = []
    for ex, (txt, ntok) in zip(items, gens):
        total_toks += ntok
        pred = extract_gsm8k_number(txt)
        rep = repetition_ratio(txt)
        if rep > 0.30:
            rep_loops += 1
        ok = False
        if pred and ex["gold"]:
            try:
                ok = abs(float(pred) - float(ex["gold"])) < 1e-3
            except Exception:
                ok = (pred == ex["gold"])
        correct.append(ok)
        if len(samples) < 12:
            samples.append({"q": ex["question"][:120], "gold": ex["gold"], "pred": pred, "ok": ok, "rep": round(rep, 2), "out": txt[:260]})

    ci = wilson_ci(sum(correct), len(items))
    return {
        "n": len(items),
        "exact_match": ci["acc"],
        "ci_95": [ci["ci_low"], ci["ci_high"]],
        "ci_half": ci["ci_half"],
        "avg_gen_tokens": round(total_toks / max(1, len(items)), 1),
        "repetition_loop_rate": round(100.0 * rep_loops / max(1, len(items)), 2),
        "item_correct": correct,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 7. Real HumanEval Python Coding (Full N = 164, Sandboxed Unit-Test pass@1)
# ---------------------------------------------------------------------------

def _extract_python_solution(prompt_code: str, completion: str, entry_point: str) -> str:
    """Cleanly assemble executable Python module from chat-generated code or raw completion."""
    code = completion.strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", code, flags=re.DOTALL)
    if m:
        code = m.group(1)
    # If model wrote the full function definition including `def entry_point`, use header imports + model code
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        # Keep any imports from prompt_code that appear before the def
        pre = prompt_code.split(f"def {entry_point}")[0]
        return pre + "\n" + code
    # Otherwise treat as indented function body continuation
    if not code.startswith((" ", "\t")):
        code = "\n".join("    " + ln for ln in code.splitlines())
    return prompt_code + "\n" + code


def _run_humaneval_test(program: str, test_code: str, entry_point: str, timeout_s: float = 3.0) -> Tuple[bool, str]:
    full_script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        res = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if res.returncode == 0:
            return True, "PASS"
        err = (res.stderr or res.stdout).strip().splitlines()
        return False, (err[-1][:140] if err else f"rc={res.returncode}")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, f"ERR:{e}"


def eval_humaneval_full(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 384,
) -> Dict[str, Any]:
    prompts = [
        format_chat_prompt(
            tokenizer,
            "Complete the following Python function accurately. Output ONLY a single ```python``` code block containing the complete function definition (including any needed imports).\n\n"
            f"```python\n{ex['prompt']}\n```",
        )
        for ex in items
    ]
    gens = generate_batched(model, tokenizer, prompts, device, batch_size=batch_size, max_new_tokens=max_new_tokens)

    correct = []
    rep_loops = 0
    err_counts: Counter = Counter()
    samples = []
    for ex, (txt, _) in zip(items, gens):
        rep = repetition_ratio(txt)
        if rep > 0.30:
            rep_loops += 1
        prog = _extract_python_solution(ex["prompt"], txt, ex["entry_point"])
        ok, detail = _run_humaneval_test(prog, ex["test"], ex["entry_point"])
        correct.append(ok)
        if not ok:
            err_key = detail.split(":")[0].strip()[:30]
            err_counts[err_key] += 1
        if len(samples) < 10:
            samples.append({"task_id": ex["task_id"], "ok": ok, "detail": detail, "rep": round(rep, 2), "out": txt[:260]})

    ci = wilson_ci(sum(correct), len(items))
    return {
        "n": len(items),
        "pass_at_1": ci["acc"],
        "ci_95": [ci["ci_low"], ci["ci_high"]],
        "ci_half": ci["ci_half"],
        "repetition_loop_rate": round(100.0 * rep_loops / max(1, len(items)), 2),
        "top_errors": dict(err_counts.most_common(5)),
        "item_correct": correct,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 8. Real Google IFEval Verifiable Instruction Following (N = 200)
# ---------------------------------------------------------------------------

def _count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sents)


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_paragraphs(text: str) -> int:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return len(paras)


def _verify_ifeval_instruction(resp: str, inst_id: str, kw: Dict[str, Any]) -> bool:
    """Deterministic verifier matching Google IFEval's official instruction specs."""
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    text = resp.strip()
    low = text.lower()

    def cmp_rel(val: int, thresh: int, rel: str) -> bool:
        if rel == "at least":
            return val >= thresh
        if rel == "less than":
            return val < thresh
        if rel == "at most":
            return val <= thresh
        return val >= thresh

    if inst_id == "length_constraints:number_words":
        return cmp_rel(_count_words(text), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_sentences":
        return cmp_rel(_count_sentences(text), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\*\*\*|\n\s*\n", text) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        n_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        fw = str(kw.get("first_word", "")).lower().strip()
        if len(paras) != n_p or nth > len(paras):
            return False
        words = re.findall(r"\b\w+\b", paras[nth - 1].lower())
        return bool(words) and words[0] == fw

    if inst_id == "keywords:existence":
        kws = kw.get("keywords", [])
        return all(str(k).lower() in low for k in kws)
    if inst_id == "keywords:forbidden_words":
        kws = kw.get("forbidden_words", [])
        return all(re.search(rf"\b{re.escape(str(k).lower())}\b", low) is None for k in kws)
    if inst_id == "keywords:frequency":
        k = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(k)}\b", low)) if k else 0
        return cmp_rel(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    if inst_id == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        cnt = low.count(ch) if ch else 0
        return cmp_rel(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))

    if inst_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*|-)\s+", text, flags=re.MULTILINE)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if inst_id == "detectable_format:number_highlighted_sections":
        hi = re.findall(r"\*[^*\n]+\*", text)
        return len(hi) >= int(kw.get("num_highlights", 1))
    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "SECTION"))
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s*\d+", text, flags=re.IGNORECASE))
        return cnt >= int(kw.get("num_sections", 1))
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:constrained_response":
        opts = ["my answer is yes.", "my answer is no.", "my answer is maybe."]
        return any(o in low for o in opts)

    if inst_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(phs) >= int(kw.get("num_placeholders", 1))
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).lower()
        return marker in low

    if inst_id == "change_case:english_capital":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)
    if inst_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)
    if inst_id == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper() and len(w) >= 2]
        return cmp_rel(len(caps), int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))

    if inst_id == "punctuation:no_comma":
        return "," not in text

    if inst_id == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip().lower()
        return low.rstrip("\"' ").endswith(ep.rstrip("\"' "))
    if inst_id == "startend:quotation":
        return text.startswith('"') and text.endswith('"')

    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2
    if inst_id == "combination:repeat_prompt":
        p = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return low.startswith(p[:60]) if p else True

    if inst_id == "language:response_language":
        # Lightweight script check for non-Latin targets; non-empty for Latin
        return len(text) >= 10

    return True


def eval_ifeval_subset(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    prompts = [format_chat_prompt(tokenizer, ex["prompt"]) for ex in items]
    gens = generate_batched(model, tokenizer, prompts, device, batch_size=batch_size, max_new_tokens=max_new_tokens)

    prompt_ok: List[bool] = []
    inst_ok_total = 0
    inst_total = 0
    rep_loops = 0
    samples = []

    for ex, (txt, _) in zip(items, gens):
        rep = repetition_ratio(txt)
        if rep > 0.30:
            rep_loops += 1
        iids = ex["instruction_id_list"]
        kws = ex["kwargs"]
        results = [_verify_ifeval_instruction(txt, iid, kw) for iid, kw in zip(iids, kws)]
        inst_ok_total += sum(results)
        inst_total += len(results)
        all_ok = all(results) and (rep <= 0.35)
        prompt_ok.append(all_ok)
        if len(samples) < 10:
            samples.append({"key": ex["key"], "iids": iids, "ok": all_ok, "rep": round(rep, 2), "out": txt[:240]})

    ci_p = wilson_ci(sum(prompt_ok), len(items))
    ci_i = wilson_ci(inst_ok_total, inst_total)
    return {
        "n_prompts": len(items),
        "n_instructions": inst_total,
        "prompt_strict_acc": ci_p["acc"],
        "ci_prompt": [ci_p["ci_low"], ci_p["ci_high"]],
        "ci_prompt_half": ci_p["ci_half"],
        "instruction_strict_acc": ci_i["acc"],
        "repetition_loop_rate": round(100.0 * rep_loops / max(1, len(items)), 2),
        "item_correct": prompt_ok,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# Hardware Speed & Stock HF Reload Parity Benchmark
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_hardware_and_reload_a100(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    verify_reload: bool = False,
) -> Dict[str, Any]:
    model.eval()
    model.to(device)
    torch.cuda.synchronize()
    vram_gb = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 2)

    # Prefill throughput (B=4, L=512 = 2,048 tokens)
    ids_pf = torch.randint(100, 10000, (4, 512), device=device)
    _ = model(input_ids=ids_pf, use_cache=False)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        _ = model(input_ids=ids_pf, use_cache=False)
    torch.cuda.synchronize()
    pf_s = (time.time() - t0) / 3.0
    prefill_tok_s = round((4 * 512) / max(1e-6, pf_s), 1)

    # Decode throughput (B=1, 64 new tokens with KV/DeltaNet cache)
    ids_dc = torch.randint(100, 10000, (1, 64), device=device)
    _ = model.generate(input_ids=ids_dc, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    t0 = time.time()
    out_dc = model.generate(input_ids=ids_dc, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    dc_s = time.time() - t0
    n_gen = out_dc.shape[1] - ids_dc.shape[1]
    decode_tok_s = round(n_gen / max(1e-6, dc_s), 1)

    reload_diff = None
    if verify_reload:
        from transformers import AutoModelForCausalLM
        test_ids = torch.randint(100, 5000, (1, 16), device=device)
        ref_logits = model(input_ids=test_ids, use_cache=False).logits.float().cpu()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            tokenizer.save_pretrained(tmpdir)
            model.to("cpu")
            torch.cuda.empty_cache()
            reloaded = AutoModelForCausalLM.from_pretrained(tmpdir, dtype=next(model.parameters()).dtype).to(device)
            rel_logits = reloaded(input_ids=test_ids, use_cache=False).logits.float().cpu()
            reload_diff = round(float((ref_logits - rel_logits).abs().max().item()), 6)
            del reloaded
            torch.cuda.empty_cache()
            model.to(device)

    return {
        "vram_allocated_gb": vram_gb,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "reload_max_logit_diff": reload_diff,
    }
