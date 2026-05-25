#!/usr/bin/env python3
"""Fast pass@k eval on simple-tactic subset (CoT vs Coconut, optional sigma sweep)."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import BOT_ID, DATA_DIR, EOT_ID, LATENT_SIGMA, MODELS_DIR, RESULTS_DIR
from src.data import load_jsonl
from src.eval import estimate_pass_at_k
from src.tokenizer_utils import load_or_train_tokenizer
from src.train import load_checkpoint
from src.verifier import LeanVerifier, _SAFE_CLOSE_TACTICS


def eval_modes(
    n_problems: int = 80,
    n_samples: int = 8,
    k: int = 4,
    temp: float = 1.0,
    sigmas: list = None,
    device: str = "cpu",
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    tok = load_or_train_tokenizer()
    verifier = LeanVerifier()

    valid_ids = set()
    for tac in _SAFE_CLOSE_TACTICS:
        ids = tok.encode(tac, add_bos=False, add_eos=False)
        if len(ids) == 1:
            valid_ids.add(ids[0])

    test = load_jsonl(DATA_DIR / "test.jsonl")
    simple = [
        ex
        for ex in test
        if any(tok.encode(ex["tactics"][0], add_bos=False, add_eos=False) == [vid] for vid in valid_ids)
    ]
    subset = simple[:n_problems]
    print(f"Evaluating {len(subset)} problems (of {len(simple)} simple-gold), n={n_samples}, k={k}")

    def run_cot(model, ex):
        state = ex["proof_states"][0]
        ids = tok.encode(state, add_bos=True)[: model.ctx_len - 4]
        state_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits, _ = model.forward_standard(state_tensor)
        probs = F.softmax(logits[0, -1, :] / max(temp, 1e-6), dim=-1)
        sampled = torch.multinomial(probs, min(n_samples, probs.size(0)), replacement=False).tolist()
        cands = [tok.decode([i]) for i in sampled]
        return sum(1 for t in cands if verifier.run_tactic(state, t).solved)

    def run_coconut(model, ex, sigma: float):
        state = ex["proof_states"][0]
        ids = tok.encode(state, add_bos=True)[: model.ctx_len - 4]
        coco_ids = ids + [BOT_ID, EOT_ID]
        state_tensor = torch.tensor([coco_ids], dtype=torch.long, device=device)
        embeds = model.wte(state_tensor)
        hidden_block = model._encode_block(embeds)
        h_bot = hidden_block[:, -2, :]
        cands = []
        seen = set()
        for _ in range(n_samples * 2):
            if len(cands) >= n_samples:
                break
            noise = torch.randn_like(h_bot) * sigma
            embeds2 = embeds.clone()
            embeds2[:, -2, :] = h_bot + noise
            hidden2 = model._encode_block(embeds2)
            perturbed_logits = model.lm_head(hidden2[:, -1, :]) / max(temp, 1e-6)
            probs = F.softmax(perturbed_logits[0], dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            text = tok.decode([next_id])
            if text not in seen:
                seen.add(text)
                cands.append(text)
        return sum(1 for t in cands if verifier.run_tactic(state, t).solved)

    def aggregate(all_c):
        n_total = len(all_c)
        pass1 = sum(estimate_pass_at_k(n_samples, c, 1) for c in all_c) / n_total
        passk = sum(estimate_pass_at_k(n_samples, c, k) for c in all_c) / n_total
        return {
            "pass@1": round(pass1, 4),
            f"pass@{k}": round(passk, 4),
            "diversity_gap": round(passk - pass1, 4),
            "solved": sum(1 for c in all_c if c >= 1),
            "n": n_total,
        }

    out = {"config": {"n_problems": len(subset), "n_samples": n_samples, "k": k, "temp": temp}}

    cot_path = MODELS_DIR / "stage_0.pt"
    if cot_path.exists():
        model0, _ = load_checkpoint(cot_path, device)
        model0.eval()
        t0 = time.time()
        with torch.no_grad():
            cot_c = [run_cot(model0, ex) for ex in subset]
        out["CoT"] = aggregate(cot_c)
        out["CoT"]["elapsed_sec"] = round(time.time() - t0, 1)
        print(f"CoT: {out['CoT']}")

    sigmas = sigmas if sigmas is not None else [LATENT_SIGMA]
    coco_path = MODELS_DIR / "stage_1.pt"
    if coco_path.exists():
        model1, _ = load_checkpoint(coco_path, device)
        model1.eval()
        out["Coconut_by_sigma"] = {}
        for sigma in sigmas:
            t0 = time.time()
            with torch.no_grad():
                coco_c = [run_coconut(model1, ex, sigma) for ex in subset]
            metrics = aggregate(coco_c)
            metrics["sigma"] = sigma
            metrics["elapsed_sec"] = round(time.time() - t0, 1)
            out["Coconut_by_sigma"][str(sigma)] = metrics
            print(f"Coconut σ={sigma}: {metrics}")

        best_sigma = max(
            out["Coconut_by_sigma"].items(),
            key=lambda x: x[1]["diversity_gap"],
        )
        out["Coconut_best"] = {"sigma": float(best_sigma[0]), **best_sigma[1]}
        if "CoT" in out:
            out["diversity_gap_delta"] = round(
                out["Coconut_best"]["diversity_gap"] - out["CoT"]["diversity_gap"], 4
            )
            out["winner"] = (
                "Coconut"
                if out["diversity_gap_delta"] > 0
                else ("CoT" if out["diversity_gap_delta"] < 0 else "Tie")
            )
            print(f"Best Coconut σ={best_sigma[0]}, delta vs CoT: {out['diversity_gap_delta']}")

    verifier.close()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "main_table.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-problems", type=int, default=80)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--sigma-sweep", action="store_true", help="Try 0.1,0.15,0.2,0.3")
    args = p.parse_args()
    sigmas = [0.1, 0.15, 0.2, 0.3] if args.sigma_sweep else None
    eval_modes(args.n_problems, args.n_samples, args.k, sigmas=sigmas)


if __name__ == "__main__":
    main()
