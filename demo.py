#!/usr/bin/env python3
"""3-minute hackathon demo for LeanCOCONUT."""
import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.cegis import CEGISProver
from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from src.data import load_jsonl
from src.model import build_model
from src.tokenizer_utils import load_or_train_tokenizer
from src.train import load_checkpoint
from src.verifier import LeanVerifier

console = Console()

DEMO_THEOREMS = [
    {
        "theorem_name": "demo_true",
        "proof_states": ["⊢ True"],
        "tactics": ["trivial"],
        "length": 1,
    },
    {
        "theorem_name": "demo_add_comm",
        "proof_states": ["⊢ ∀ n m : ℕ, n + m = m + n"],
        "tactics": ["intro n m", "ring"],
        "length": 2,
    },
    {
        "theorem_name": "demo_and",
        "proof_states": ["h : P ∧ Q\n⊢ P"],
        "tactics": ["exact h.1"],
        "length": 1,
    },
]


def run_demo():
    console.print(Panel.fit("[bold]LeanCOCONUT[/bold] — Latent Vericoding Demo", border_style="cyan"))
    device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")
    tokenizer = load_or_train_tokenizer()

    stage0 = MODELS_DIR / "stage_0.pt"
    stage1 = MODELS_DIR / "stage_1.pt"
    if not stage0.exists():
        console.print("[yellow]No checkpoints found. Run: python -m src.train --all-stages[/yellow]")
        return

    cot_model, _ = load_checkpoint(stage0, device)
    coconut_model, _ = load_checkpoint(stage1 if stage1.exists() else stage0, device)
    verifier = LeanVerifier()

    for thm in DEMO_THEOREMS:
        console.print(f"\n[bold]Theorem:[/bold] {thm['theorem_name']}")
        console.print(f"[dim]State:[/dim] {thm['proof_states'][0]}")

        cot_prover = CEGISProver(
            cot_model, tokenizer, verifier, mode="cot", k=3, max_steps=5, budget_sec=15, max_refinements=1
        )
        coco_prover = CEGISProver(
            coconut_model, tokenizer, verifier, mode="coconut", k=3, max_steps=5, budget_sec=15, max_refinements=1
        )

        cot_result = cot_prover.prove(thm)
        coco_result = coco_prover.prove(thm)

        console.print(f"  CoT:      {'✓' if cot_result.success else '✗'} → {cot_result.tactics_used}")
        console.print(f"  Coconut:  {'✓' if coco_result.success else '✗'} → {coco_result.tactics_used}")

    verifier.close()

    table_path = RESULTS_DIR / "main_table.json"
    if table_path.exists():
        results = json.loads(table_path.read_text())
        t = Table(title="Evaluation Summary (miniF2F)")
        t.add_column("Metric")
        t.add_column("CoT")
        t.add_column("Coconut")
        for key in ["pass@1", "pass@8", "diversity_gap", "avg_lean_calls"]:
            t.add_row(
                key,
                str(results.get("CoT", {}).get(key, "N/A")),
                str(results.get("Coconut", {}).get(key, "N/A")),
            )
        console.print(t)
    else:
        console.print("[dim]Run eval for full table: python -m src.eval --compare[/dim]")

    console.print(
        "\n[bold]Claim:[/bold] Coconut latent diversity → proof search diversity.\n"
        "Verify with: python -m src.eval --compare && python -m src.analysis --diversity-gap"
    )


if __name__ == "__main__":
    run_demo()
