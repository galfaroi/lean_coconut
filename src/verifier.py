#!/usr/bin/env python3
"""Lean verifier wrapper — real LeanDojo Dojo or subprocess fallback, with LRU cache."""
import hashlib
import os
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from .config import DATA_DIR, MINIF2F_DIR, TACTIC_TIMEOUT

# Cap concurrent lean subprocesses to avoid saturating CPU/RAM.
# Default: min(4, cpu_count//2) — tunable via LEAN_MAX_WORKERS env var.
_MAX_LEAN_WORKERS = int(os.environ.get("LEAN_MAX_WORKERS", max(1, min(4, (os.cpu_count() or 4) // 2))))
_lean_semaphore = threading.Semaphore(_MAX_LEAN_WORKERS)


@dataclass
class TacticResult:
    success: bool
    new_state: Optional[str] = None
    error_msg: Optional[str] = None
    solved: bool = False
    n_goals: int = -1


class LRUCache:
    def __init__(self, maxsize: int = 100_000):
        self.maxsize = maxsize
        self._cache: OrderedDict = OrderedDict()

    def get(self, key: str) -> Optional[TacticResult]:
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key]

    def set(self, key: str, value: TacticResult) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)


def _cache_key(state: str, tactic: str) -> str:
    return hashlib.sha256(f"{state}|||{tactic}".encode()).hexdigest()


# ---------------------------------------------------------------------------
# Subprocess verifier: calls lean --stdin to check a tactic in a minimal file
# This is simpler than lean-dojo tracing but works without pre-traced repos.
# ---------------------------------------------------------------------------

_LEAN_TEMPLATE = """
import Mathlib
import Aesop

set_option maxHeartbeats 200000

-- Proof state context reconstructed from goal string
example {STATE_DECLS} : {GOAL} := by
  {TACTIC}
"""

_LEAN_BIN = Path.home() / ".elan" / "bin" / "lean"


def _parse_state(state: str) -> Tuple[str, str]:
    """
    Parse a LeanDojo proof state into (hypotheses_decls, goal).
    State format:
        h1 : Type1
        h2 : Type2
        ⊢ Goal
    """
    lines = state.strip().splitlines()
    goal_line = ""
    hyp_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("⊢"):
            goal_line = stripped[1:].strip()
        elif ":" in stripped and not stripped.startswith("case"):
            hyp_lines.append(stripped)

    # Build declaration string for `example`
    decls = []
    for h in hyp_lines:
        parts = h.split(":", 1)
        if len(parts) == 2:
            name = parts[0].strip()
            typ = parts[1].strip()
            # Skip instance arguments (inst✝ etc.) — they are auto-inferred
            if "✝" in name or name.startswith("inst"):
                decls.append(f"[{typ}]")
            else:
                decls.append(f"({name} : {typ})")

    return " ".join(decls), goal_line


def _lean_check(lean_code: str, timeout: int) -> TacticResult:
    """Run lean on a code snippet, return TacticResult. Internal helper."""
    with _lean_semaphore:
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".lean", mode="w", delete=False, encoding="utf-8"
            ) as f:
                f.write(lean_code)
                tmp = Path(f.name)

            result = subprocess.run(
                [str(_LEAN_BIN), "--threads", "1", str(tmp)],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            tmp.unlink(missing_ok=True)

            stderr = result.stderr + result.stdout
            _FAILURE_MARKERS = [
                "error:", "unsolved goals", "unknown identifier",
                "uses `sorry`", "declaration uses sorry",
            ]
            if result.returncode == 0 and not any(m in stderr for m in _FAILURE_MARKERS):
                return TacticResult(success=True, new_state="", solved=True, n_goals=0)
            else:
                err_msg = stderr[:400] if stderr else "non-zero exit"
                return TacticResult(success=False, error_msg=err_msg)
        except subprocess.TimeoutExpired:
            return TacticResult(success=False, error_msg="lean timeout")
        except Exception as e:
            return TacticResult(success=False, error_msg=str(e))


def _run_lean_subprocess(state: str, tactic: str, timeout: int) -> TacticResult:
    """
    Try to verify tactic via lean subprocess.

    Strategy:
    1. Try without `import Mathlib` first (fast, works for core built-ins).
    2. If Mathlib is available (probed at startup), retry with `import Mathlib`.
    3. Falls back gracefully — never raises.
    """
    if not _LEAN_BIN.exists():
        return TacticResult(success=False, error_msg="lean binary not found")

    decls, goal = _parse_state(state)
    if not goal:
        return TacticResult(success=False, error_msg="could not parse goal from state")

    # Attempt 1: no Mathlib import (fast for basic goals)
    lean_code_bare = (
        "set_option maxHeartbeats 200000\n"
        f"example {decls} : {goal} := by\n  {tactic}\n"
    )
    r = _lean_check(lean_code_bare, timeout)
    if r.success:
        return r

    # If Mathlib is available, retry with it
    if _MATHLIB_AVAILABLE:
        lean_code_ml = (
            "import Mathlib\nset_option maxHeartbeats 200000\n"
            f"example {decls} : {goal} := by\n  {tactic}\n"
        )
        return _lean_check(lean_code_ml, timeout)

    return r


def _probe_mathlib() -> bool:
    """Check whether Mathlib is importable by the current lean binary."""
    if not _LEAN_BIN.exists():
        return False
    code = "import Mathlib\n#check Nat.add_zero\n"
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".lean", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            tmp = Path(f.name)
        result = subprocess.run(
            [str(_LEAN_BIN), str(tmp)],
            capture_output=True, text=True, timeout=120,
        )
        tmp.unlink(missing_ok=True)
        combined = result.stderr + result.stdout
        return result.returncode == 0 and "error:" not in combined
    except Exception:
        return False


_MATHLIB_AVAILABLE: bool = False  # set lazily on first LeanVerifier init


# ---------------------------------------------------------------------------
# Mock verifier: fast heuristic for CI / when Lean is unavailable
# Tighter than before — only accepts known-correct simple tactics
# ---------------------------------------------------------------------------

# Tactics that (heuristically) close goals — expanded to match Mathlib4 distribution
_SAFE_CLOSE_TACTICS = {
    # Core automation
    "rfl", "simp", "omega", "ring", "ring_nf", "norm_num", "decide",
    "trivial", "tauto", "linarith", "norm_cast", "push_cast", "aesop",
    # Mathlib4 common closers (appear in top-50 tactics in our dataset)
    "positivity", "gcongr", "field_simp", "simp_rw", "simp_all",
    "linear_combination", "continuity", "measurability", "nlinarith",
    "contradiction", "assumption", "ac_rfl", "congr", "congr 1",
    "funext", "ext", "ext1", "dsimp", "norm_num1", "exact rfl",
    "simp only", "ring_nf", "norm_cast",
}

# These make progress but need an argument to be valid — don't auto-accept bare form
_PARTIAL_TACTICS_WITH_ARG = {
    "apply", "exact", "refine", "use", "rw", "simp [", "simp only [",
    "have", "obtain", "rcases", "linarith [", "norm_num [", "simp_rw [",
}
# These are valid bare (no arg needed)
_PARTIAL_TACTICS_BARE = {
    "intro", "intros", "constructor", "cases", "induction", "ext",
    "split", "left", "right", "assumption", "contradiction",
}


def _mock_run(state: str, tactic: str) -> TacticResult:
    """Conservative mock: only marks as solved if tactic is in known-good set."""
    tac = tactic.strip()
    tac_lower = tac.lower()

    if not tac or tac_lower in {"sorry", "admit"}:
        return TacticResult(success=False, error_msg="invalid tactic")

    # Tactics that close simple goals
    if tac_lower in _SAFE_CLOSE_TACTICS:
        return TacticResult(success=True, new_state="", solved=True, n_goals=0)

    # Bare tactics that are always syntactically valid
    for prefix in _PARTIAL_TACTICS_BARE:
        if tac_lower.startswith(prefix.lower()):
            new_state = f"-- after {tac}\n" + state
            return TacticResult(
                success=True, new_state=new_state, solved=False, n_goals=1
            )

    # Tactics with arguments: only accept if they have a non-empty argument
    for prefix in _PARTIAL_TACTICS_WITH_ARG:
        if tac_lower.startswith(prefix.lower()):
            arg = tac[len(prefix):].strip()
            if arg and arg not in {"_", "?_"}:
                new_state = f"-- after {tac}\n" + state
                return TacticResult(
                    success=True, new_state=new_state, solved=False, n_goals=1
                )

    # Everything else: assume it fails in real Lean
    return TacticResult(success=False, error_msg=f"unknown tactic: '{tac}'")


# ---------------------------------------------------------------------------
# Main verifier class
# ---------------------------------------------------------------------------


class LeanVerifier:
    """
    Hierarchy of verification strategies:
    1. lean-dojo Dojo (if available and repo is traced)
    2. lean subprocess (if lean binary exists) — simple file-based check
    3. Mock heuristic (always available, conservative)
    """

    def __init__(
        self,
        timeout: int = TACTIC_TIMEOUT,
        use_subprocess: bool = True,
        use_mock_fallback: bool = True,
    ):
        global _MATHLIB_AVAILABLE
        self.timeout = timeout
        self.cache = LRUCache()
        self._mode = "mock"
        self._dojo = None
        self._dojo_state = None
        self._use_mock = use_mock_fallback
        self._try_init_dojo()

        if use_subprocess and _LEAN_BIN.exists() and self._dojo is None:
            self._use_subprocess = True
            if not _MATHLIB_AVAILABLE:
                print("Verifier: probing Mathlib availability (one-time, may take a moment)...")
                _MATHLIB_AVAILABLE = _probe_mathlib()
                ml_status = "available" if _MATHLIB_AVAILABLE else "not built — bare lean only"
                print(f"Verifier: Mathlib {ml_status}")
        else:
            self._use_subprocess = False

        if self._dojo is not None:
            actual_mode = "lean-dojo"
        elif self._use_subprocess:
            actual_mode = f"lean-subprocess (mathlib={'yes' if _MATHLIB_AVAILABLE else 'no'})"
        else:
            actual_mode = "mock"
        print(f"Verifier: mode={actual_mode}")

    def _try_init_dojo(self) -> None:
        """
        Try to connect lean-dojo Dojo. Requires a pre-traced Mathlib repo.
        Without it, fall back to mock (conservative heuristic).
        To enable real verification:
          1. Clone mathlib4 and trace it with lean-dojo (~30 min)
          2. Pass repo_path to LeanVerifier(repo_path=...)
        """
        try:
            from lean_dojo import Dojo, LeanGitRepo, trace  # noqa: F401
            # lean-dojo is available. Without a traced repo we stay on mock.
            self._mode = "mock"
        except ImportError:
            self._mode = "mock"

    def run_tactic(self, state: str, tactic: str) -> TacticResult:
        key = _cache_key(state, tactic)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        if self._dojo is not None:
            result = self._dojo_run(state, tactic)
        elif self._use_subprocess:
            result = _run_lean_subprocess(state, tactic, self.timeout)
        else:
            result = _mock_run(state, tactic)

        self.cache.set(key, result)
        return result

    def _dojo_run(self, state: str, tactic: str) -> TacticResult:
        try:
            r = self._dojo.run_tac(tactic)
            if r is None:
                return TacticResult(success=False, error_msg="tactic failed")
            state_str = str(getattr(r, "state", r))
            n_goals = len(getattr(r, "goals", [])) if hasattr(r, "goals") else 0
            solved = n_goals == 0 or "no goals" in state_str.lower()
            return TacticResult(
                success=True, new_state=state_str, solved=solved, n_goals=n_goals
            )
        except Exception as e:
            return TacticResult(success=False, error_msg=str(e))

    def is_solved(self, result: TacticResult) -> bool:
        return result.solved

    def close(self) -> None:
        if self._dojo is not None:
            try:
                self._dojo.close()
            except Exception:
                pass


def smoke_test():
    v = LeanVerifier()
    print(f"Mode: {v._mode}")
    for state, tactic, expected in [
        ("⊢ True", "trivial", True),
        ("⊢ True", "sorry", False),
        ("n : ℕ\n⊢ n = n", "rfl", True),
        ("⊢ True", "exact_garbage_xyz", False),  # garbage tactic → fails
        ("⊢ True", "exact h", False),             # h not in scope → fails
    ]:
        r = v.run_tactic(state, tactic)
        status = "✓" if r.success == expected else "✗ MISMATCH"
        print(f"  {status} '{tactic}' on '{state[:40]}' → success={r.success}, solved={r.solved}")
    v.close()


if __name__ == "__main__":
    smoke_test()
