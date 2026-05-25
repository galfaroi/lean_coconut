#!/usr/bin/env python3
"""Data pipeline: miniF2F + Mathlib pairs + BPE tokenizer."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from .config import (
    DATA_DIR,
    MAX_PROOF_LEN,
    MAX_TACTIC_TOKENS,
    MATHLIB_PAIRS_TARGET,
    MINIF2F_DIR,
    SYNTH_FALLBACK_SIZE,
)
from .tokenizer_utils import LeanTokenizer, load_or_train_tokenizer

# ---------------------------------------------------------------------------
# Synthetic fallback (when LeanDojo / miniF2F unavailable)
# ---------------------------------------------------------------------------

SYNTH_TACTICS = [
    "rfl",
    "simp",
    "omega",
    "ring",
    "norm_num",
    "decide",
    "intro h",
    "exact h",
    "apply Nat.add_comm",
    "constructor",
    "cases h",
    "induction n",
    "rw [h]",
    "ext",
    "funext",
]

SYNTH_STATES = [
    "⊢ ∀ n m : ℕ, n + m = m + n",
    "h : P ∧ Q\n⊢ P",
    "⊢ ∀ n : ℕ, 0 + n = n",
    "n : ℕ\n⊢ n + 0 = n",
    "a b : ℕ\nh : a = b\n⊢ b = a",
    "⊢ True",
    "x y : ℤ\n⊢ x + y = y + x",
]


def generate_synthetic_pairs(n: int = SYNTH_FALLBACK_SIZE) -> List[Dict[str, Any]]:
    random.seed(42)
    examples = []
    for i in range(n):
        length = random.randint(1, 5)
        state = random.choice(SYNTH_STATES)
        tactics = [random.choice(SYNTH_TACTICS) for _ in range(length)]
        examples.append(
            {
                "theorem_name": f"synth_{i}",
                "proof_states": [state] * (length + 1),
                "tactics": tactics,
                "length": length,
                "source": "synthetic",
            }
        )
    return examples


# ---------------------------------------------------------------------------
# miniF2F loader
# ---------------------------------------------------------------------------


def _parse_lean_file(path: Path) -> Optional[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    name = path.stem
    # Extract theorem statement
    m = re.search(
        r"(theorem|lemma)\s+(\w+)[^:]*:\s*([^\n:=]+)",
        text,
        re.DOTALL,
    )
    if not m:
        return None
    thm_name = m.group(2)
    statement = m.group(3).strip()
    # Extract proof tactics (lines after := by)
    tactics = []
    by_match = re.search(r":=\s*by\s*\n(.*)", text, re.DOTALL)
    if by_match:
        proof_block = by_match.group(1)
        for line in proof_block.split("\n"):
            line = line.strip()
            if not line or line.startswith("--") or line.startswith("/-"):
                continue
            line = re.sub(r"\s*--.*$", "", line).strip()
            if line and line not in ("·", "|"):
                tactics.append(line.rstrip(","))
    has_sorry_only = len(tactics) == 1 and tactics[0] == "sorry"
    if not tactics:
        tactics = []
    length = len(tactics)
    if length > MAX_PROOF_LEN:
        return None
    initial_state = f"⊢ {statement}"
    if length == 0:
        proof_states = [initial_state]
    else:
        proof_states = [initial_state]
        for t in tactics[:-1]:
            proof_states.append(f"{initial_state}\n-- after: {t}")
        proof_states.append(f"{initial_state}\n-- after all tactics")
    return {
        "theorem_name": thm_name,
        "proof_states": proof_states[: max(length + 1, 1)],
        "tactics": tactics,
        "length": length,
        "source": "minif2f",
        "file": str(path),
        "statement": statement,
        "has_proof": not has_sorry_only and length > 0,
        "eval_only": has_sorry_only or length == 0,
    }


def load_minif2f_examples() -> List[Dict[str, Any]]:
    if not MINIF2F_DIR.exists():
        print(f"WARN: miniF2F not at {MINIF2F_DIR}")
        return []
    examples = []
    split_map = {
        "train": ["train", "Train"],
        "valid": ["valid", "Valid"],
        "test": ["test", "Test"],
    }
    search_roots = [
        MINIF2F_DIR,
        MINIF2F_DIR / "MiniF2F",
    ]
    for split, names in split_map.items():
        for root in search_roots:
            for name in names:
                split_dir = root / name
                if not split_dir.exists():
                    continue
                for path in sorted(split_dir.rglob("*.lean")):
                    if path.name.endswith(".lean") and path.name[0].isupper() and path.parent == split_dir:
                        continue  # skip aggregator modules
                    ex = _parse_lean_file(path)
                    if ex:
                        ex["split"] = split
                        examples.append(ex)
    # Deduplicate by theorem name
    seen = set()
    unique = []
    for ex in examples:
        key = ex["theorem_name"]
        if key not in seen:
            seen.add(key)
            unique.append(ex)
    return unique


# ---------------------------------------------------------------------------
# LeanDojo Mathlib extraction (optional)
# ---------------------------------------------------------------------------


def load_mathlib_pairs(max_pairs: int = MATHLIB_PAIRS_TARGET) -> List[Dict[str, Any]]:
    try:
        from lean_dojo import LeanGitRepo, trace

        cache = DATA_DIR / "leandojo_cache"
        cache.mkdir(parents=True, exist_ok=True)
        repo = LeanGitRepo(
            "https://github.com/leanprover-community/mathlib4",
            "v4.3.0",
            cache_dir=str(cache),
        )
        traced = trace(repo, build_deps=False)
        pairs = []
        for thm in traced.get_traced_theorems():
            if len(pairs) >= max_pairs:
                break
            try:
                traj = thm.get_trajectory()
            except Exception:
                continue
            if not traj or len(traj) > MAX_PROOF_LEN:
                continue
            states, tactics = [], []
            for step in traj:
                if hasattr(step, "state"):
                    states.append(str(step.state))
                if hasattr(step, "action"):
                    tactics.append(str(step.action).strip())
            if len(tactics) < 1 or len(tactics) > MAX_PROOF_LEN:
                continue
            pairs.append(
                {
                    "theorem_name": thm.theorem.full_name,
                    "proof_states": states[: len(tactics) + 1] if states else [""] * (len(tactics) + 1),
                    "tactics": tactics,
                    "length": len(tactics),
                    "source": "mathlib",
                }
            )
        return pairs[:max_pairs]
    except Exception as e:
        print(f"WARN: LeanDojo Mathlib extraction failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def build_corpus_for_bpe(examples: List[Dict[str, Any]]) -> List[str]:
    corpus = []
    for ex in examples:
        for s in ex.get("proof_states", []):
            corpus.append(s)
        for t in ex.get("tactics", []):
            corpus.append(t)
    return corpus


def assign_splits(
    examples: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    train, val, test = [], [], []
    for ex in examples:
        sp = ex.get("split", "train")
        if sp == "test":
            test.append(ex)
        elif sp == "valid":
            val.append(ex)
        else:
            train.append(ex)
    if not train and examples:
        random.seed(42)
        shuffled = list(examples)
        random.shuffle(shuffled)
        n = len(shuffled)
        train = shuffled[: int(0.8 * n)]
        val = shuffled[int(0.8 * n) : int(0.9 * n)]
        test = shuffled[int(0.9 * n) :]
    return {"train": train, "val": val, "test": test}


def write_jsonl(path: Path, examples: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare_dataset(use_synthetic_only: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    minif2f = load_minif2f_examples()
    trainable = [ex for ex in minif2f if ex.get("has_proof") and not ex.get("eval_only")]
    eval_examples = [ex for ex in minif2f if ex.get("eval_only") or ex.get("split") in ("test", "valid")]

    # miniF2F benchmark problems are mostly `sorry` — use statement-only for eval
    for ex in eval_examples:
        stmt = ex.get("statement", "")
        if stmt and not ex.get("proof_states"):
            ex["proof_states"] = [f"⊢ {stmt}"]
        elif ex.get("proof_states") and ex["proof_states"][0] and not str(ex["proof_states"][0]).startswith("⊢"):
            ex["proof_states"] = [f"⊢ {ex['proof_states'][0]}"]

    if use_synthetic_only or not trainable:
        print("Training on synthetic tactic traces")
        train_examples = generate_synthetic_pairs(SYNTH_FALLBACK_SIZE)
    else:
        train_examples = list(trainable)

    mathlib = load_mathlib_pairs()
    if mathlib:
        print(f"Added {len(mathlib)} Mathlib pairs")
        train_examples.extend(mathlib)

    if len(train_examples) < 500:
        print("Augmenting train with synthetic data")
        train_examples.extend(generate_synthetic_pairs(2000))

    # Assign splits explicitly
    test_ex = [ex for ex in eval_examples if ex.get("split") == "test"]
    val_ex = [ex for ex in eval_examples if ex.get("split") == "valid"]
    if not test_ex:
        test_ex = eval_examples
    if not val_ex:
        val_ex = test_ex[: max(1, len(test_ex) // 5)]

    random.seed(42)
    random.shuffle(train_examples)
    n_hold = max(1, len(train_examples) // 20)
    val_from_train = train_examples[:n_hold]
    train_examples = train_examples[n_hold:]
    # miniF2F valid/test have no gold tactics — hold out synthetic for train val loss
    if val_ex and all(ex.get("length", 0) == 0 for ex in val_ex):
        val_ex = val_from_train
    elif not val_ex:
        val_ex = val_from_train

    splits = {
        "train": train_examples,
        "val": val_ex,
        "test": test_ex,
    }
    examples = train_examples + val_ex + test_ex
    corpus = build_corpus_for_bpe(examples)
    tok = load_or_train_tokenizer(corpus)
    print(f"Tokenizer vocab size: {tok.vocab_size}")

    for name, split_ex in splits.items():
        write_jsonl(DATA_DIR / f"{name}.jsonl", split_ex)
    return splits


def verify_stats() -> None:
    for split in ["train", "val", "test"]:
        path = DATA_DIR / f"{split}.jsonl"
        exs = load_jsonl(path)
        if not exs:
            print(f"{split}: 0 examples")
            continue
        lengths = [ex["length"] for ex in exs]
        tactics = [t for ex in exs for t in ex["tactics"]]
        print(f"\n=== {split} ===")
        print(f"  Total examples: {len(exs)}")
        print(f"  Length distribution: {dict(Counter(lengths))}")
        print(f"  Mean proof length: {sum(lengths)/len(lengths):.2f}")
        print(f"  Top tactics: {Counter(tactics).most_common(10)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Clone miniF2F if missing")
    parser.add_argument("--prepare", action="store_true", help="Build dataset splits")
    parser.add_argument("--verify", action="store_true", help="Print dataset stats")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic data only")
    args = parser.parse_args()

    if args.download and not MINIF2F_DIR.exists():
        import subprocess

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/yangky11/miniF2F-lean4",
                str(MINIF2F_DIR),
            ],
            check=False,
        )

    if args.prepare:
        prepare_dataset(use_synthetic_only=args.synthetic)
    if args.verify or not any((DATA_DIR / f"{s}.jsonl").exists() for s in ["train", "val", "test"]):
        if not (DATA_DIR / "train.jsonl").exists():
            prepare_dataset(use_synthetic_only=args.synthetic)
        verify_stats()


if __name__ == "__main__":
    main()
