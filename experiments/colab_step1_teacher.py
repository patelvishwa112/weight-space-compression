"""
Step 1 on Colab L4: Load ibm-granite/granite-4.2-3b (Aug 25, 2026, 3.66B) and
measure exact teacher baselines on:
  1. ARC-Challenge (allenai/ai2_arc, full official test split: 1,172 questions)
  2. MMLU (cais/mmlu, deterministic stratified 570-question test sample: 10/subject x 57 subjects)
  3. WikiText-2 Perplexity (wikitext-2-raw-v1 test split)
  4. Real L4 GPU VRAM, prefill throughput, and autoregressive decode tok/s.

Note: Kernel state persists in Colab session `ws-exp` across `colab exec` calls!
"""

import gc
import json
import math
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "ibm-granite/granite-4.2-3b"
DEVICE = "cuda"

print(f"[Colab L4] Loading {MODEL_ID} in bfloat16...")
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
teacher = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(DEVICE).eval()
print(f"Loaded in {time.perf_counter()-t0:.1f}s | GPU alloc: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# Parameter breakdown
n_total = sum(p.numel() for p in teacher.parameters())
n_emb = sum(p.numel() for n, p in teacher.named_parameters() if "embed_tokens" in n or "lm_head" in n)
n_mlp = sum(p.numel() for n, p in teacher.named_parameters() if ".mlp." in n)
print(
    f"Params -> Total: {n_total/1e9:.3f}B | Emb+Head: {n_emb/1e9:.3f}B | "
    f"Non-Emb Backbone: {(n_total-n_emb)/1e9:.3f}B | MLP: {n_mlp/1e9:.3f}B "
    f"({100*n_mlp/n_total:.1f}% total, {100*n_mlp/(n_total-n_emb):.1f}% non-emb)"
)

# Load standard public benchmarks
print("[Data] Loading ARC-Challenge, MMLU (570 stratified), and WikiText-2...")
arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
arc_val = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation"))
arc_test = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))

mmlu_all = load_dataset("cais/mmlu", "all", split="test")
# Deterministic 10 questions per subject across all 57 subjects = 570 questions
by_subj = {}
for row in mmlu_all:
    s = row["subject"]
    if len(by_subj.get(s, [])) < 10:
        by_subj.setdefault(s, []).append(row)
mmlu_test = [r for s in sorted(by_subj) for r in by_subj[s]]

wt2_train_raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
wt2_test_raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
wt2_calib_texts = [t.strip() for t in wt2_train_raw["text"] if len(t.strip()) > 200][:256]
wt2_test_text = "\n\n".join([t for t in wt2_test_raw["text"] if t.strip()])
wt2_test_ids = tok(wt2_test_text, return_tensors="pt")["input_ids"][0]
print(f"Loaded: ARC(tr={len(arc_train)}, val={len(arc_val)}, te={len(arc_test)}), MMLU={len(mmlu_test)}, WT2_test_tokens={len(wt2_test_ids)}")

LETTER_MAP = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "A": "A", "B": "B", "C": "C", "D": "D", "E": "E"}


def format_arc(item):
    q = item["question"].strip()
    labels = [LETTER_MAP.get(l, l) for l in item["choices"]["label"]]
    texts = item["choices"]["text"]
    opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
    ans = LETTER_MAP.get(item["answerKey"], item["answerKey"])
    prompt = f"Question: {q}\n{opts}\nAnswer with the letter only (A, B, C, or D).\nAnswer:"
    return prompt, labels, ans


def format_mmlu(item):
    q = item["question"].strip()
    labels = ["A", "B", "C", "D"]
    opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, item["choices"]))
    ans = labels[int(item["answer"])]
    subj = item["subject"].replace("_", " ")
    prompt = f"Subject: {subj}\nQuestion: {q}\n{opts}\nAnswer with the letter only (A, B, C, or D).\nAnswer:"
    return prompt, labels, ans


@torch.no_grad()
def eval_mc(model, items, formatter, batch_size=16):
    model.eval()
    tok.padding_side = "left"
    # Precompute single-token IDs for " A", " B", " C", " D", " E"
    letter_ids = {l: tok.encode(" " + l, add_special_tokens=False)[0] for l in ["A", "B", "C", "D", "E"]}
    n_correct = 0
    n_top1_vocab = 0
    valid_masses = []
    margins = []
    n_total = len(items)

    for start in range(0, n_total, batch_size):
        batch = items[start : start + batch_size]
        parsed = [formatter(x) for x in batch]
        prompts = [p[0] for p in parsed]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        logits = model(**enc).logits[:, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        top1_ids = logits.argmax(dim=-1).tolist()

        for i, (_, labels, ans) in enumerate(parsed):
            cand_ids = [letter_ids[l] for l in labels if l in letter_ids]
            cand_logits = [logits[i, cid].item() for cid in cand_ids]
            best_idx = int(torch.tensor(cand_logits).argmax().item())
            ans_id = letter_ids[ans]
            if labels[best_idx] == ans:
                n_correct += 1
            if top1_ids[i] == ans_id:
                n_top1_vocab += 1
            valid_masses.append(sum(probs[i, cid].item() for cid in cand_ids))
            other_max = max([logits[i, cid].item() for cid in cand_ids if cid != ans_id] or [0.0])
            margins.append(logits[i, ans_id].item() - other_max)

    return {
        "acc_mc": n_correct / n_total,
        "acc_top1_vocab": n_top1_vocab / n_total,
        "valid_prob_mass": sum(valid_masses) / n_total,
        "mean_margin": sum(margins) / n_total,
    }


@torch.no_grad()
def eval_wikitext2_ppl(model, token_ids, seq_len=512, n_chunks=40):
    model.eval()
    total_nll = 0.0
    total_tok = 0
    max_chunks = min(n_chunks, (len(token_ids) - 1) // seq_len)
    for c in range(max_chunks):
        chunk = token_ids[c * seq_len : (c + 1) * seq_len + 1].unsqueeze(0).to(DEVICE)
        inp = chunk[:, :-1]
        tgt = chunk[:, 1:]
        logits = model(input_ids=inp).logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_tok += tgt.numel()
    return math.exp(min(total_nll / max(total_tok, 1), 50.0))


@torch.no_grad()
def measure_gpu_speed(model):
    model.eval()
    torch.cuda.empty_cache()
    # 1. Batched prefill (B=8, L=256)
    inp = torch.randint(100, 10000, (8, 256), device=DEVICE)
    _ = model(input_ids=inp)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = model(input_ids=inp)
    torch.cuda.synchronize()
    prefill_tok_s = (8 * 256 * 10) / (time.perf_counter() - t0)

    # 2. Single-stream autoregressive KV-cache decode (64 tokens)
    prompt_ids = torch.randint(100, 10000, (1, 64), device=DEVICE)
    _ = model.generate(prompt_ids, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = model.generate(prompt_ids, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    decode_tok_s = 64.0 / (time.perf_counter() - t0)

    vram_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    return {"prefill_tok_s": prefill_tok_s, "decode_tok_s": decode_tok_s, "weight_vram_gb": vram_gb}


t0 = time.perf_counter()
arc_res = eval_mc(teacher, arc_test, format_arc, batch_size=16)
mmlu_res = eval_mc(teacher, mmlu_test, format_mmlu, batch_size=16)
ppl = eval_wikitext2_ppl(teacher, wt2_test_ids, seq_len=512, n_chunks=40)
spd = measure_gpu_speed(teacher)
print(f"\n[TEACHER BASELINE — {MODEL_ID}] evaluated in {time.perf_counter()-t0:.1f}s:")
print("  ARC-Challenge (1172):", {k: round(v, 4) for k, v in arc_res.items()})
print("  MMLU (570, 57 subj): ", {k: round(v, 4) for k, v in mmlu_res.items()})
print(f"  WikiText-2 PPL:       {ppl:.2f}")
print("  Speed & VRAM:        ", {k: round(v, 2) for k, v in spd.items()})

TEACHER_BASELINE = {
    "model_id": MODEL_ID,
    "params_total": n_total,
    "params_emb_head": n_emb,
    "params_non_emb": n_total - n_emb,
    "params_mlp": n_mlp,
    "arc_test": arc_res,
    "mmlu_test": mmlu_res,
    "wikitext2_ppl": ppl,
    **spd,
}
with open("/content/granite_results.json", "w") as f:
    json.dump({"teacher": TEACHER_BASELINE, "runs": []}, f, indent=2)
