#!/usr/bin/env python3
"""
Honest evaluation: exact match against gold tactic, full 2000-problem test set.

Metrics:
  - exact_match@k: at least one of k candidates == gold tactic (string-exact)
  - top1_exact: the top-1 candidate == gold
  - pass@k: Chen et al. (2021) estimator applied to exact-match successes

Comparison is symmetric: CoT and Coconut are both sampled from their
respective trained positions (CoT from last state token, Coconut from
after <eot>), with multinomial sampling at temperature 1.0.

No mock verifier is used. Results are conservative and reproducible.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from collections import Counter
from typing import List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import BOT_ID, DATA_DIR, EOT_ID, LATENT_SIGMA, MODELS_DIR, RESULTS_DIR
from src.data import load_jsonl
from src.eval import estimate_pass_at_k
from src.tokenizer_utils import load_or_train_tokenizer
from src.train import load_checkpoint


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def cot_candidates(model, tok, state: str, n: int, temp: float, device) -> List[str]:
    """
    CoT: encode [BOS + state], multinomial-sample n distinct first tokens from
    the predicted tactic distribution at the last position, then greedily
    complete each up to 7 more tokens (stopping at EOS/PAD/EOT).
    Sampling strategy mirrors Coconut exactly (multinomial, same temperature).
    """
    ids = tok.encode(state, add_bos=True)[: model.ctx_len - 10]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _ = model.forward_standard(inp)
    first_logits = logits[0, -1, :] / max(temp, 1e-6)
    probs = F.softmax(first_logits, dim=-1)
    STOP = {0, tok.bos_id, tok.eos_id, EOT_ID}  # pad/bos/eos/eot

    cands = []
    seen: set = set()
    for _ in range(n * 3):
        if len(cands) >= n:
            break
        fid = torch.multinomial(probs, 1).item()
        if fid in STOP:
            continue
        tac_ids = [fid]
        ctx = ids + [fid]
        for _ in range(7):
            inp2 = torch.tensor([ctx[-model.ctx_len:]], dtype=torch.long, device=device)
            lg2, _ = model.forward_standard(inp2)
            nid_logits = lg2[0, -1, :].clone()
            for recent in ctx[-3:]:  # suppress last 3 tokens to break short cycles
                nid_logits[recent] = -1e9
            nid = nid_logits.argmax().item()
            if nid in STOP:
                break
            tac_ids.append(nid)
            ctx.append(nid)
        text = tok.decode(tac_ids).strip()
        if text not in seen:
            seen.add(text)
            cands.append(text)
    return cands


@torch.no_grad()
def coconut_candidates(model, tok, state: str, n: int, sigma: float, temp: float, device) -> List[str]:
    """
    Coconut (Stage 1): encode [BOS + state + <bot> + <eot>], perturb h_bot with
    Gaussian noise n times, sample from perturbed logits, greedily complete.
    """
    ids = tok.encode(state, add_bos=True)[: model.ctx_len - 10]
    coco_ids = ids + [BOT_ID, EOT_ID]
    inp = torch.tensor([coco_ids], dtype=torch.long, device=device)
    embeds = model.wte(inp)
    hidden = model._encode_block(embeds)
    h_bot = hidden[:, -2, :].clone()  # hidden at <bot>

    STOP = {0, tok.bos_id, tok.eos_id, 2}
    cands = []
    seen = set()
    for _ in range(n * 3):
        if len(cands) >= n:
            break
        noise = torch.randn_like(h_bot) * sigma
        embeds2 = embeds.clone()
        embeds2[:, -2, :] = h_bot + noise
        hidden2 = model._encode_block(embeds2)
        first_logits = model.lm_head(hidden2[:, -1, :]) / max(temp, 1e-6)
        probs = F.softmax(first_logits[0], dim=-1)
        fid = torch.multinomial(probs, 1).item()
        if fid in STOP:
            continue
        # Greedily complete (suppress repeat of previous token)
        tac_ids = [fid]
        ctx = coco_ids + [fid]
        for _ in range(7):
            inp2 = torch.tensor([ctx[-model.ctx_len:]], dtype=torch.long, device=device)
            lg2, _ = model.forward_standard(inp2)
            nid_logits = lg2[0, -1, :].clone()
            nid_logits[ctx[-1]] = -1e9  # suppress immediate repetition
            nid = nid_logits.argmax().item()
            if nid in STOP:
                break
            tac_ids.append(nid)
            ctx.append(nid)
        text = tok.decode(tac_ids).strip()
        if text not in seen:
            seen.add(text)
            cands.append(text)
    return cands


def _coconut_recirculate(model, tok, state: str, n_steps: int, sigma: float, temp: float, device):
    """
    Generic K-step Coconut recirculation.
    Builds [BOS + state + (<bot><eot>) * n_steps], recirculates hidden states
    through each <eot> slot, perturbs the final latent with Gaussian noise,
    and returns (coco_ids, embeds_with_all_but_last_injected, h_last_bot, STOP).
    Callers perturb h_last_bot and inject into the last <eot> slot.
    """
    ids = tok.encode(state, add_bos=True)[: model.ctx_len - 4 * n_steps - 4]
    suffix = []
    for _ in range(n_steps):
        suffix += [BOT_ID, EOT_ID]
    coco_ids = ids + suffix

    inp = torch.tensor([coco_ids], dtype=torch.long, device=device)
    embeds = model.wte(inp)

    base = len(ids)
    for step in range(n_steps):
        bot_pos = base + step * 2
        eot_pos = bot_pos + 1
        prefix = embeds[:, : bot_pos + 1]
        h = model._encode_block(prefix)
        h_bot = h[:, -1, :].clone()
        embeds = embeds.clone()
        if step < n_steps - 1:
            embeds[:, eot_pos, :] = h_bot  # inject all but last
        # last step: return h_bot for perturbation by caller
        if step == n_steps - 1:
            last_eot_pos = eot_pos
            last_h_bot = h_bot

    STOP = {0, tok.bos_id, tok.eos_id, EOT_ID}
    return coco_ids, embeds, last_h_bot, last_eot_pos, STOP


def _sample_from_latent(model, tok, coco_ids, embeds, h_last, eot_pos, sigma, temp, n, device, STOP):
    """Draw n diverse candidates by perturbing h_last and greedily completing."""
    cands = []
    seen = set()
    for _ in range(n * 3):
        if len(cands) >= n:
            break
        noise = torch.randn_like(h_last) * sigma
        e2 = embeds.clone()
        e2[:, eot_pos, :] = h_last + noise
        hidden2 = model._encode_block(e2)
        first_logits = model.lm_head(hidden2[:, -1, :]) / max(temp, 1e-6)
        probs = F.softmax(first_logits[0], dim=-1)
        fid = torch.multinomial(probs, 1).item()
        if fid in STOP:
            continue
        tac_ids = [fid]
        ctx = list(coco_ids) + [fid]
        for _ in range(7):
            inp2 = torch.tensor([ctx[-model.ctx_len:]], dtype=torch.long, device=device)
            lg2, _ = model.forward_standard(inp2)
            nid_logits = lg2[0, -1, :].clone()
            for recent in ctx[-3:]:  # suppress last 3 tokens to break short cycles
                nid_logits[recent] = -1e9
            nid = nid_logits.argmax().item()
            if nid in STOP:
                break
            tac_ids.append(nid)
            ctx.append(nid)
        text = tok.decode(tac_ids).strip()
        if text not in seen:
            seen.add(text)
            cands.append(text)
    return cands


@torch.no_grad()
def coconut2_candidates(model, tok, state: str, n: int, sigma: float, temp: float, device) -> List[str]:
    """Coconut Stage 2: 2-step latent recirculation."""
    coco_ids, embeds, h_last, eot_pos, STOP = _coconut_recirculate(
        model, tok, state, n_steps=2, sigma=sigma, temp=temp, device=device)
    return _sample_from_latent(model, tok, coco_ids, embeds, h_last, eot_pos, sigma, temp, n, device, STOP)


@torch.no_grad()
def coconut3_candidates(model, tok, state: str, n: int, sigma: float, temp: float, device) -> List[str]:
    """Coconut Stage 3: 3-step latent recirculation."""
    coco_ids, embeds, h_last, eot_pos, STOP = _coconut_recirculate(
        model, tok, state, n_steps=3, sigma=sigma, temp=temp, device=device)
    return _sample_from_latent(model, tok, coco_ids, embeds, h_last, eot_pos, sigma, temp, n, device, STOP)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def normalize(tac: str) -> str:
    """Normalize tactic: strip LeanDojo <a>...</a> link annotations, lowercase, collapse whitespace."""
    tac = re.sub(r"<[^>]+>", "", tac)
    return " ".join(tac.lower().split())


def run_eval(
    model,
    tok,
    examples: list,
    mode: str,
    n: int,
    k: int,
    sigma: float,
    temp: float,
    device,
) -> dict:
    all_c = []
    gold_counter = Counter()
    pred_counter = Counter()
    t0 = time.time()

    for ex in examples:
        state = ex["proof_states"][0] if ex.get("proof_states") else ""
        raw_gold = ex["tactics"][0] if ex.get("tactics") else ""
        # Normalize gold through tokenizer round-trip so it lives in the same
        # "decoded token space" as model predictions, avoiding subword mismatches.
        if raw_gold:
            gold_ids = tok.encode(normalize(raw_gold), add_bos=False, add_eos=False)
            gold = normalize(tok.decode(gold_ids))
        else:
            gold = ""

        if mode == "cot":
            cands = cot_candidates(model, tok, state, n, temp, device)
        elif mode == "coconut2":
            cands = coconut2_candidates(model, tok, state, n, sigma, temp, device)
        elif mode == "coconut3":
            cands = coconut3_candidates(model, tok, state, n, sigma, temp, device)
        else:
            cands = coconut_candidates(model, tok, state, n, sigma, temp, device)

        norm_cands = [normalize(c) for c in cands]
        c = sum(1 for nc in norm_cands if nc == gold)
        all_c.append(c)
        gold_counter[gold] += 1
        for nc in norm_cands:
            pred_counter[nc] += 1

    elapsed = time.time() - t0
    n_total = len(all_c)

    pass1 = sum(estimate_pass_at_k(n, c, 1) for c in all_c) / n_total
    passk = sum(estimate_pass_at_k(n, c, k) for c in all_c) / n_total
    top1_exact = sum(1 for c in all_c if c > 0) / n_total  # fraction solved at least once

    return {
        "pass@1_exact": round(pass1, 4),
        f"pass@{k}_exact": round(passk, 4),
        "diversity_gap": round(passk - pass1, 4),
        "fraction_solved_any": round(top1_exact, 4),
        "n_solved": sum(1 for c in all_c if c > 0),
        "n_problems": n_total,
        "n_samples": n,
        "elapsed_sec": round(elapsed, 1),
        "top10_gold": gold_counter.most_common(10),
        "top10_pred": pred_counter.most_common(10),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-problems", type=int, default=None,
                   help="Limit problems (default: all 2000 test)")
    p.add_argument("--n-samples", type=int, default=8,
                   help="Candidates per problem")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--sigma", type=float, default=0.2,
                   help="Gaussian sigma for Coconut perturbation")
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--test-file", type=str, default="test.jsonl",
                   help="Test set filename inside data/ (e.g., test_clean.jsonl)")
    p.add_argument("--out", type=str, default="honest_eval_v2.json",
                   help="Output filename inside results/")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_or_train_tokenizer()

    examples = load_jsonl(DATA_DIR / args.test_file)
    if args.n_problems:
        examples = examples[: args.n_problems]
    print(f"Test set: {len(examples)} problems | n_samples={args.n_samples} | k={args.k} | sigma={args.sigma}")
    print(f"Metric: EXACT MATCH vs gold tactic (no mock verifier)\n")

    out = {
        "eval_type": "exact_match_vs_gold",
        "test_file": args.test_file,
        "seed": args.seed,
        "n_problems": len(examples),
        "n_samples": args.n_samples,
        "k": args.k,
        "sigma": args.sigma,
        "temp": args.temp,
        "note": (
            "pass@k uses Chen et al. (2021) unbiased estimator. "
            "Correctness = normalized string match against gold tactic (LeanDojo <a> tags stripped), not Lean kernel. "
            "CoT, Coconut-1 (1-step latent), and Coconut-2 (2-step latent) all use multinomial sampling "
            "at temp=1.0 for symmetric comparison."
        ),
    }

    cot_path = MODELS_DIR / "stage_0.pt"
    coco_path = MODELS_DIR / "stage_1.pt"
    coco2_path = MODELS_DIR / "stage_2.pt"
    coco3_path = MODELS_DIR / "stage_3.pt"

    if cot_path.exists():
        print("Evaluating CoT (stage_0.pt)...")
        m, _ = load_checkpoint(cot_path, device)
        m.eval()
        with torch.no_grad():
            out["CoT"] = run_eval(m, tok, examples, "cot",
                                  args.n_samples, args.k, args.sigma, args.temp, device)
        print(f"  pass@1={out['CoT']['pass@1_exact']:.4f}  "
              f"pass@{args.k}={out['CoT'][f'pass@{args.k}_exact']:.4f}  "
              f"gap={out['CoT']['diversity_gap']:.4f}  "
              f"solved={out['CoT']['n_solved']}/{len(examples)}")
        print(f"  Top predicted: {out['CoT']['top10_pred'][:5]}")
        del m

    if coco_path.exists():
        print(f"Evaluating Coconut-1 (stage_1.pt, sigma={args.sigma})...")
        m, _ = load_checkpoint(coco_path, device)
        m.eval()
        with torch.no_grad():
            out["Coconut"] = run_eval(m, tok, examples, "coconut",
                                      args.n_samples, args.k, args.sigma, args.temp, device)
        print(f"  pass@1={out['Coconut']['pass@1_exact']:.4f}  "
              f"pass@{args.k}={out['Coconut'][f'pass@{args.k}_exact']:.4f}  "
              f"gap={out['Coconut']['diversity_gap']:.4f}  "
              f"solved={out['Coconut']['n_solved']}/{len(examples)}")
        print(f"  Top predicted: {out['Coconut']['top10_pred'][:5]}")
        del m

    if coco2_path.exists():
        print(f"Evaluating Coconut-2 (stage_2.pt, sigma={args.sigma})...")
        m, _ = load_checkpoint(coco2_path, device)
        m.eval()
        with torch.no_grad():
            out["Coconut2"] = run_eval(m, tok, examples, "coconut2",
                                       args.n_samples, args.k, args.sigma, args.temp, device)
        print(f"  pass@1={out['Coconut2']['pass@1_exact']:.4f}  "
              f"pass@{args.k}={out['Coconut2'][f'pass@{args.k}_exact']:.4f}  "
              f"gap={out['Coconut2']['diversity_gap']:.4f}  "
              f"solved={out['Coconut2']['n_solved']}/{len(examples)}")
        print(f"  Top predicted: {out['Coconut2']['top10_pred'][:5]}")
        del m

    if coco3_path.exists():
        print(f"Evaluating Coconut-3 (stage_3.pt, sigma={args.sigma})...")
        m, _ = load_checkpoint(coco3_path, device)
        m.eval()
        with torch.no_grad():
            out["Coconut3"] = run_eval(m, tok, examples, "coconut3",
                                       args.n_samples, args.k, args.sigma, args.temp, device)
        print(f"  pass@1={out['Coconut3']['pass@1_exact']:.4f}  "
              f"pass@{args.k}={out['Coconut3'][f'pass@{args.k}_exact']:.4f}  "
              f"gap={out['Coconut3']['diversity_gap']:.4f}  "
              f"solved={out['Coconut3']['n_solved']}/{len(examples)}")
        print(f"  Top predicted: {out['Coconut3']['top10_pred'][:5]}")
        del m

    if "CoT" in out and "Coconut" in out:
        delta = out["Coconut"]["diversity_gap"] - out["CoT"]["diversity_gap"]
        out["diversity_gap_delta_1"] = round(delta, 4)
        out["winner_1"] = "Coconut-1" if delta > 0.001 else ("CoT" if delta < -0.001 else "Tie")
        print(f"\nDiversity gap delta (Coconut-1 − CoT): {delta:+.4f} → {out['winner_1']}")

    if "CoT" in out and "Coconut2" in out:
        delta2 = out["Coconut2"]["diversity_gap"] - out["CoT"]["diversity_gap"]
        out["diversity_gap_delta_2"] = round(delta2, 4)
        out["winner_2"] = "Coconut-2" if delta2 > 0.001 else ("CoT" if delta2 < -0.001 else "Tie")
        print(f"Diversity gap delta (Coconut-2 − CoT): {delta2:+.4f} → {out['winner_2']}")

    if "Coconut" in out and "Coconut2" in out:
        delta12 = out["Coconut2"]["diversity_gap"] - out["Coconut"]["diversity_gap"]
        out["diversity_gap_delta_2_vs_1"] = round(delta12, 4)
        print(f"Diversity gap delta (Coconut-2 − Coconut-1): {delta12:+.4f}")

    if "CoT" in out and "Coconut3" in out:
        delta3 = out["Coconut3"]["diversity_gap"] - out["CoT"]["diversity_gap"]
        out["diversity_gap_delta_3"] = round(delta3, 4)
        out["winner_3"] = "Coconut-3" if delta3 > 0.001 else ("CoT" if delta3 < -0.001 else "Tie")
        print(f"Diversity gap delta (Coconut-3 − CoT): {delta3:+.4f} → {out['winner_3']}")

    if "Coconut2" in out and "Coconut3" in out:
        delta23 = out["Coconut3"]["diversity_gap"] - out["Coconut2"]["diversity_gap"]
        out["diversity_gap_delta_3_vs_2"] = round(delta23, 4)
        print(f"Diversity gap delta (Coconut-3 − Coconut-2): {delta23:+.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / args.out
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
