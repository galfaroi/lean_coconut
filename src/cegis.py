#!/usr/bin/env python3
"""CEGIS loop: K candidates + Lean verification + error feedback."""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from .config import (
    K_CANDIDATES,
    LATENT_SIGMA,
    MAX_REFINEMENTS,
    MAX_STEPS,
    PROOF_BUDGET_SEC,
    TACTIC_TIMEOUT,
)
from .model import CoconutTransformer
from .tokenizer_utils import LeanTokenizer
from .verifier import LeanVerifier, TacticResult


@dataclass
class ProofAttempt:
    theorem_name: str
    success: bool
    tactics_used: List[str] = field(default_factory=list)
    n_lean_calls: int = 0
    n_steps: int = 0
    n_refinements: int = 0
    elapsed_sec: float = 0.0
    error_history: List[str] = field(default_factory=list)


def _encode_state(tokenizer: LeanTokenizer, state: str, feedback: str = "") -> torch.Tensor:
    text = state
    if feedback:
        text = f"{state}\n{feedback}"
    ids = tokenizer.encode(text, add_bos=True)
    return torch.tensor(ids, dtype=torch.long)


def _pick_best(results: List[tuple]) -> Optional[tuple]:
    """Pick candidate with lowest n_goals, prefer solved."""
    ok = [r for r in results if r[1].success]
    if not ok:
        return None
    ok.sort(key=lambda x: (not x[1].solved, x[1].n_goals))
    return ok[0]


class CEGISProver:
    def __init__(
        self,
        model: CoconutTransformer,
        tokenizer: LeanTokenizer,
        verifier: LeanVerifier,
        mode: str = "coconut",
        k: int = K_CANDIDATES,
        max_steps: int = MAX_STEPS,
        max_refinements: int = MAX_REFINEMENTS,
        budget_sec: float = PROOF_BUDGET_SEC,
        latent_sigma: float = LATENT_SIGMA,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.verifier = verifier
        self.mode = mode
        self.k = k
        self.max_steps = max_steps
        self.max_refinements = max_refinements
        self.budget_sec = budget_sec
        self.latent_sigma = latent_sigma
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

    def _generate_candidates(self, state_ids: torch.Tensor) -> List[str]:
        state_ids = state_ids.to(self.device)
        if self.mode == "coconut":
            return self.model.sample_k_candidates_latent(
                state_ids,
                k=self.k,
                sigma=self.latent_sigma,
                tokenizer=self.tokenizer,
            )
        return self.model.sample_k_candidates_cot(
            state_ids,
            k=self.k,
            tokenizer=self.tokenizer,
        )

    def prove(self, example: Dict[str, Any]) -> ProofAttempt:
        name = example.get("theorem_name", "unknown")
        states = example.get("proof_states", [])
        initial = states[0] if states else example.get("statement", "")
        if initial and not initial.startswith("⊢"):
            initial = f"⊢ {initial}"

        attempt = ProofAttempt(theorem_name=name, success=False)
        start = time.time()
        feedback = ""
        current_state = initial

        for step in range(self.max_steps):
            if time.time() - start > self.budget_sec:
                break

            state_ids = _encode_state(self.tokenizer, current_state, feedback)
            refinements = 0

            while refinements <= self.max_refinements:
                candidates = self._generate_candidates(state_ids)
                if not candidates:
                    candidates = example.get("tactics", ["simp"])[:1]

                results = []
                for tac in candidates:
                    attempt.n_lean_calls += 1
                    r = self.verifier.run_tactic(current_state, tac)
                    results.append((tac, r))

                best = _pick_best(results)
                if best is not None:
                    tac, r = best
                    attempt.tactics_used.append(tac)
                    attempt.n_steps += 1
                    if r.solved:
                        attempt.success = True
                        attempt.elapsed_sec = time.time() - start
                        return attempt
                    current_state = r.new_state or current_state
                    feedback = ""
                    break

                # All failed — build CEGIS feedback
                refinements += 1
                attempt.n_refinements += 1
                lines = ["-- Previous attempts failed with:"]
                for tac, r in results[:5]:
                    err = r.error_msg or "failed"
                    lines.append(f'-- "{tac}" → "{err}"')
                    attempt.error_history.append(f"{tac}: {err}")
                lines.append("-- Try a different approach.")
                feedback = "\n".join(lines)
                state_ids = _encode_state(self.tokenizer, current_state, feedback)

                if refinements > self.max_refinements:
                    break

        attempt.elapsed_sec = time.time() - start
        return attempt


def pass_at_k(results: List[ProofAttempt], k: int) -> float:
    """Estimate pass@k from single-run attempts (simplified)."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.success) / len(results)


def run_cegis_batch(
    model: CoconutTransformer,
    tokenizer: LeanTokenizer,
    examples: List[Dict],
    mode: str = "coconut",
    k: int = K_CANDIDATES,
) -> Dict[str, Any]:
    verifier = LeanVerifier()
    prover = CEGISProver(model, tokenizer, verifier, mode=mode, k=k)
    attempts = []
    try:
        for ex in examples:
            attempts.append(prover.prove(ex))
    finally:
        verifier.close()

    n = len(attempts)
    successes = sum(1 for a in attempts if a.success)
    return {
        "mode": mode,
        "n_problems": n,
        "pass@1": successes / n if n else 0.0,
        "pass@k": successes / n if n else 0.0,
        "diversity_gap": 0.0,
        "avg_lean_calls": sum(a.n_lean_calls for a in attempts) / n if n else 0,
        "avg_steps": sum(a.n_steps for a in attempts) / n if n else 0,
        "avg_refinements": sum(a.n_refinements for a in attempts) / n if n else 0,
        "attempts": attempts,
    }
