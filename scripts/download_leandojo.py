#!/usr/bin/env python3
"""
Download cat-searcher/leandojo-benchmark-4-random-sft from HuggingFace and
convert to our multi-step JSONL format for the Coconut curriculum.

Each HF row: {full_name, state, tactic, target_state, ...}
Consecutive rows with the same full_name are sequential proof steps.
We group them into multi-step sequences:
  {proof_states: [s0, s1, ...], tactics: [t0, t1, ...], length: k, ...}

Usage:
    python scripts/download_leandojo.py --train 50000 --test 2000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"


def strip_lean_links(text: str) -> str:
    """Remove LeanDojo <a>...</a> link annotations from tactic strings."""
    return re.sub(r"<[^>]+>", "", text).strip()


def group_into_sequences(rows: list[dict]) -> list[dict]:
    """
    Group consecutive rows by full_name into multi-step proof sequences.
    Consecutive rows sharing the same full_name are sequential proof steps.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        name = row["full_name"]
        if name not in groups:
            order.append(name)
        groups[name].append(row)

    sequences = []
    for name in order:
        steps = groups[name]
        # Verify state continuity: target_state[i] ~= state[i+1]
        proof_states = [steps[0]["state"]]
        tactics = []
        for step in steps:
            tac = strip_lean_links(step["tactic"])
            if not tac:
                continue
            tactics.append(tac)
            proof_states.append(step["target_state"])

        if not tactics:
            continue
        # Trim proof_states to len(tactics)+1
        proof_states = proof_states[: len(tactics) + 1]

        sequences.append({
            "theorem_name": name,
            "proof_states": proof_states,
            "tactics": tactics,
            "length": len(tactics),
            "source": "leandojo",
        })
    return sequences


def download_split(split: str, n: int, verbose: bool = True) -> list[dict]:
    from datasets import load_dataset
    if verbose:
        print(f"Streaming {n} rows from split='{split}'...")
    ds = load_dataset(
        "cat-searcher/leandojo-benchmark-4-random-sft",
        split=split,
        streaming=True,
    )
    rows = []
    for row in ds:
        rows.append({
            "full_name": row["full_name"],
            "state": row["state"],
            "tactic": row["tactic"],
            "target_state": row["target_state"],
        })
        if len(rows) >= n:
            break
    if verbose:
        print(f"  Downloaded {len(rows)} rows.")
    return rows


def build_test_flat(rows: list[dict]) -> list[dict]:
    """
    For evaluation, keep individual (state, tactic) pairs as single-step examples.
    Gold tactic is tactics[0]; evaluation compares against this.
    """
    examples = []
    for row in rows:
        tac = strip_lean_links(row["tactic"])
        if not tac or not row["state"].strip():
            continue
        examples.append({
            "theorem_name": row["full_name"],
            "proof_states": [row["state"]],
            "tactics": [tac],
            "length": 1,
            "source": "leandojo_test",
        })
    return examples


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {len(examples)} examples → {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=int, default=50000, help="Train rows to download")
    p.add_argument("--test", type=int, default=2000, help="Test rows to download")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="Fraction of train sequences to hold out for val")
    p.add_argument("--retrain-tokenizer", action="store_true",
                   help="Force tokenizer retraining on new corpus")
    args = p.parse_args()

    # --- Download ---
    train_rows = download_split("train", args.train)
    test_rows  = download_split("test",  args.test)

    # --- Convert ---
    train_seqs = group_into_sequences(train_rows)
    test_flat  = build_test_flat(test_rows)

    print(f"\nTrain sequences: {len(train_seqs)}")
    from collections import Counter
    lc = Counter(ex["length"] for ex in train_seqs)
    for l in sorted(lc)[:8]:
        print(f"  length={l}: {lc[l]}")
    print(f"Test flat examples: {len(test_flat)}")

    # --- Split train → train + val ---
    import random
    random.seed(42)
    random.shuffle(train_seqs)
    n_val = max(1, int(len(train_seqs) * args.val_frac))
    val_seqs   = train_seqs[:n_val]
    train_seqs = train_seqs[n_val:]

    # --- Write ---
    write_jsonl(DATA_DIR / "train.jsonl", train_seqs)
    write_jsonl(DATA_DIR / "val.jsonl",   val_seqs)
    write_jsonl(DATA_DIR / "test_leandojo.jsonl", test_flat)

    # --- Retrain tokenizer ---
    print("\nRetraining BPE tokenizer on new corpus...")
    from src.tokenizer_utils import load_or_train_tokenizer
    corpus = []
    for ex in train_seqs + val_seqs:
        corpus.extend(ex["proof_states"])
        corpus.extend(ex["tactics"])
    tok = load_or_train_tokenizer(corpus, force_retrain=True)
    print(f"Tokenizer vocab size: {tok.vocab_size}")

    print("\nDone. Now run:")
    print("  python -m src.train --all-stages --epochs 5 --force-stage2")


if __name__ == "__main__":
    main()
