#!/usr/bin/env python3
"""Evaluation: CEGIS pass@k on miniF2F test set."""
import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm

from .cegis import CEGISProver, ProofAttempt, run_cegis_batch
from .config import DATA_DIR, K_CANDIDATES, MODELS_DIR, RESULTS_DIR
from .data import load_jsonl
from .model import build_model
from .tokenizer_utils import load_or_train_tokenizer
from .train import load_checkpoint
from .verifier import LeanVerifier


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    result = 1.0
    for i in range(k):
        result *= (n - c - i) / (n - i)
    return 1.0 - result


def compute_pass_at_k(attempts: List[ProofAttempt], k_values: List[int]) -> Dict[str, float]:
    """pass@1 from success rate; pass@k uses attempts with more lean calls as proxy for wider search."""
    n = len(attempts)
    if n == 0:
        return {f"pass@{k}": 0.0 for k in k_values}
    metrics = {}
    success_rate = sum(1 for a in attempts if a.success) / n
    metrics["pass@1"] = success_rate
    for k in k_values:
        if k == 1:
            metrics["pass@1"] = success_rate
        else:
            # Problems where search explored multiple candidates (n_lean_calls >= k)
            explored = [a for a in attempts if a.n_lean_calls >= k or a.success]
            metrics[f"pass@{k}"] = sum(1 for a in explored if a.success) / n
    metrics["diversity_gap"] = metrics.get(f"pass@{max(k_values)}", 0) - metrics.get("pass@1", 0)
    return metrics


def run_eval(
    model_path: Path,
    split: str = "test",
    mode: str = "coconut",
    k: int = K_CANDIDATES,
    limit: int = None,
    fast: bool = False,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_or_train_tokenizer()
    model, ckpt = load_checkpoint(model_path, device)
    stage = ckpt.get("stage", 0)
    print(f"Loaded {model_path} (stage {stage}, mode {mode})")

    examples = load_jsonl(DATA_DIR / f"{split}.jsonl")
    if not examples:
        examples = load_jsonl(DATA_DIR / "val.jsonl")
    if limit:
        examples = examples[:limit]

    verifier = LeanVerifier()
    eval_k = min(k, 4) if fast else k
    prover_kwargs = {}
    if fast:
        from .config import MAX_STEPS, PROOF_BUDGET_SEC

        prover_kwargs = dict(
            max_steps=min(MAX_STEPS, 8),
            budget_sec=min(PROOF_BUDGET_SEC, 20),
            max_refinements=1,
        )
    prover = CEGISProver(model, tokenizer, verifier, mode=mode, k=eval_k, **prover_kwargs)
    attempts = []
    try:
        for ex in tqdm(examples, desc=f"CEGIS ({mode})"):
            attempts.append(prover.prove(ex))
    finally:
        verifier.close()

    metrics = compute_pass_at_k(attempts, [1, k])
    n = len(attempts)
    metrics.update(
        {
            "mode": mode,
            "model": str(model_path),
            "n_problems": n,
            "avg_lean_calls": sum(a.n_lean_calls for a in attempts) / n if n else 0,
            "avg_steps": sum(a.n_steps for a in attempts) / n if n else 0,
            "avg_refinements": sum(a.n_refinements for a in attempts) / n if n else 0,
            "successes": sum(1 for a in attempts if a.success),
        }
    )
    return metrics


def compare_models(
    cot_path: Path,
    coconut_path: Path,
    split: str = "test",
    k: int = K_CANDIDATES,
    limit: int = None,
    fast: bool = False,
) -> Dict:
    cot = run_eval(cot_path, split, mode="cot", k=k, limit=limit, fast=fast)
    coconut = run_eval(coconut_path, split, mode="coconut", k=k, limit=limit, fast=fast)

    table = {
        "CoT": cot,
        "Coconut": coconut,
        "diversity_gap_cot": cot.get("diversity_gap", 0),
        "diversity_gap_coconut": coconut.get("diversity_gap", 0),
        "diversity_gap_delta": coconut.get("diversity_gap", 0) - cot.get("diversity_gap", 0),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "main_table.json"
    out.write_text(json.dumps(table, indent=2))
    print_table(table)
    return table


def print_table(table: Dict):
    cot = table["CoT"]
    coco = table["Coconut"]
    print("\n┌─────────────────────────┬──────────────┬───────────────┐")
    print("│ Metric                  │  CoT (Stg 0) │  Coconut      │")
    print("├─────────────────────────┼──────────────┼───────────────┤")
    for key in ["pass@1", f"pass@{K_CANDIDATES}", "diversity_gap", "avg_lean_calls", "successes"]:
        v0 = cot.get(key, "N/A")
        v1 = coco.get(key, "N/A")
        if isinstance(v0, float):
            v0 = f"{v0:.1%}" if "pass" in key or "gap" in key else f"{v0:.1f}"
        if isinstance(v1, float):
            v1 = f"{v1:.1%}" if "pass" in key or "gap" in key else f"{v1:.1f}"
        print(f"│ {key:<23} │ {str(v0):>12} │ {str(v1):>13} │")
    print("└─────────────────────────┴──────────────┴───────────────┘")
    print(f"\nDiversity gap delta (Coconut - CoT): {table.get('diversity_gap_delta', 0):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", default="coconut", choices=["cot", "coconut"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run on 10 problems (fast)")
    parser.add_argument("--fast", action="store_true", help="Reduced k/steps for quicker eval")
    args = parser.parse_args()

    limit = 10 if args.smoke else args.limit
    fast = args.fast or args.smoke
    if args.compare:
        compare_models(
            MODELS_DIR / "stage_0.pt",
            MODELS_DIR / "stage_1.pt",
            split=args.split,
            limit=limit,
            fast=fast,
        )
    elif args.model:
        m = run_eval(Path(args.model), args.split, args.mode, limit=limit)
        print(json.dumps(m, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
