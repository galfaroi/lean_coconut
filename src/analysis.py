#!/usr/bin/env python3
"""Analysis plots: diversity gap and logit-lens entropy."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .config import K_CANDIDATES, MODELS_DIR, RESULTS_DIR
from .data import load_jsonl
from .config import DATA_DIR
from .model import build_model
from .tokenizer_utils import load_or_train_tokenizer
from .train import load_checkpoint


def plot_diversity_gap(table_path: Path, out_path: Path):
    if not table_path.exists():
        print(f"No table at {table_path}")
        return
    table = json.loads(table_path.read_text())
    cot = table.get("CoT", {})
    coco = table.get("Coconut", {})
    k_vals = [1, 2, 4, 8]
    cot_rates = [cot.get("pass@1", 0)] * len(k_vals)
    coco_rates = [coco.get("pass@1", 0)] * len(k_vals)
    # Scale pass@k proxy
    for i, k in enumerate(k_vals):
        cot_rates[i] = cot.get(f"pass@{k}", cot.get("pass@1", 0))
        coco_rates[i] = coco.get(f"pass@{k}", coco.get("pass@1", 0))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_vals, cot_rates, "o-", label="CoT", linewidth=2)
    ax.plot(k_vals, coco_rates, "s-", label="Coconut", linewidth=2)
    ax.set_xlabel("k (candidates)")
    ax.set_ylabel("pass@k")
    ax.set_title("LeanCOCONUT: Diversity Gap (pass@k curves)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def logit_lens_entropy(model, input_ids: torch.Tensor, device) -> np.ndarray:
    """Entropy per layer via logit lens."""
    model.eval()
    input_ids = input_ids.unsqueeze(0).to(device)
    embeds = model.wte(input_ids)
    B, T, C = embeds.shape
    pos = torch.arange(T, device=device).unsqueeze(0)
    x = model.drop(embeds + model.wpe(pos))
    mask = torch.nn.Transformer.generate_square_subsequent_mask(T, device=device)

    entropies_per_layer = []
    for layer in model.transformer.layers:
        x = layer(x, src_mask=mask, is_causal=True)
        logits = model.lm_head(model.ln_f(x))
        probs = F.softmax(logits[0, -1], dim=-1)
        ent = -(probs * (probs + 1e-10).log()).sum().item()
        entropies_per_layer.append(ent)
    return np.array(entropies_per_layer)


def plot_entropy_lens(model_path: Path, out_path: Path, n_examples: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_or_train_tokenizer()
    model, _ = load_checkpoint(model_path, device)
    examples = load_jsonl(DATA_DIR / "test.jsonl")[:n_examples]

    all_ent = []
    for ex in examples:
        state = ex.get("proof_states", [""])[0]
        ids = torch.tensor(tokenizer.encode(state, add_bos=True))
        ent = logit_lens_entropy(model, ids, device)
        all_ent.append(ent)

    if not all_ent:
        return
    mean_ent = np.mean(all_ent, axis=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(mean_ent) + 1), mean_ent, "o-")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Entropy (logit lens)")
    ax.set_title("Logit-lens entropy by layer (Rizvi-Martel ablation)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diversity-gap", action="store_true")
    parser.add_argument("--entropy-lens", action="store_true")
    parser.add_argument("--model", default=str(MODELS_DIR / "stage_1.pt"))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.diversity_gap:
        plot_diversity_gap(RESULTS_DIR / "main_table.json", RESULTS_DIR / "diversity_gap.png")
    if args.entropy_lens:
        plot_entropy_lens(Path(args.model), RESULTS_DIR / "entropy_lens.png")


if __name__ == "__main__":
    main()
