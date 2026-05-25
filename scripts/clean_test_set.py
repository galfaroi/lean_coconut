#!/usr/bin/env python3
"""
Build a leakage-free test set by removing any test examples whose
(state, tactic) fingerprint also appears in train.

Outputs:
  - data/test_clean.jsonl
  - data/leakage_removed.jsonl (the removed examples, for audit trail)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR
from src.data import load_jsonl


def fingerprint(ex):
    s = (ex.get("proof_states", [""])[0] or "").strip()
    t = (ex.get("tactics", [""])[0] or "").strip()
    return hashlib.sha1(f"{s}||{t}".encode()).hexdigest()


def main():
    train = load_jsonl(DATA_DIR / "train.jsonl")
    test = load_jsonl(DATA_DIR / "test.jsonl")
    print(f"Loaded train={len(train)} test={len(test)}")

    train_fps = {fingerprint(ex) for ex in train}

    clean, removed = [], []
    for ex in test:
        if fingerprint(ex) in train_fps:
            removed.append(ex)
        else:
            clean.append(ex)

    out_clean = DATA_DIR / "test_clean.jsonl"
    out_removed = DATA_DIR / "leakage_removed.jsonl"
    with out_clean.open("w") as f:
        for ex in clean:
            f.write(json.dumps(ex) + "\n")
    with out_removed.open("w") as f:
        for ex in removed:
            f.write(json.dumps(ex) + "\n")

    print(f"Clean test set: {len(clean)}/{len(test)} examples → {out_clean}")
    print(f"Removed (leakage): {len(removed)} examples → {out_removed}")
    if removed:
        print("\nSample of removed examples:")
        for ex in removed[:3]:
            state_preview = (ex.get("proof_states", [""])[0] or "")[:60]
            tac = ex.get("tactics", [""])[0]
            print(f"  state={state_preview!r}... tactic={tac!r}")


if __name__ == "__main__":
    main()
