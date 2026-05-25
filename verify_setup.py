#!/usr/bin/env python3
"""Verify LeanCOCONUT environment setup."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
errors = []


def check(name, fn):
    try:
        fn()
        print(f"  OK  {name}")
        return True
    except Exception as e:
        print(f"  FAIL {name}: {e}")
        errors.append(name)
        return False


def main():
    print("LeanCOCONUT setup verification\n")

    check("torch", lambda: __import__("torch"))
    import torch

    if torch.cuda.is_available():
        print(f"       GPU: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"       Memory: {mem_gb:.1f} GB")
        if mem_gb < 20:
            errors.append("gpu_memory")
            print("  WARN GPU memory < 20GB")
    else:
        print("  WARN CUDA not available (training will be slow)")

    check("transformers", lambda: __import__("transformers"))
    check("tokenizers", lambda: __import__("tokenizers"))
    check("sentencepiece", lambda: __import__("sentencepiece"))

    def check_leandojo():
        import lean_dojo

        print(f"       lean-dojo version: {getattr(lean_dojo, '__version__', 'unknown')}")

    if not check("lean-dojo", check_leandojo):
        print("       (optional: requires Python 3.9+; verifier uses mock mode)")

    for d in ["data", "models", "results", "src"]:
        p = ROOT / d
        if not p.exists():
            p.mkdir(parents=True)
        print(f"  OK  directory {d}/")

    lean_bin = Path.home() / ".elan" / "bin" / "lean"
    if lean_bin.exists() or __import__("shutil").which("lean"):
        print("  OK  lean binary found")
    else:
        print("  WARN lean not in PATH (install elan for real verification)")

    minif2f = ROOT / "data" / "miniF2F-lean4"
    if minif2f.exists():
        print(f"  OK  miniF2F at {minif2f}")
    else:
        print("  WARN miniF2F not cloned yet (run: git clone https://github.com/yangky11/miniF2F-lean4 data/miniF2F-lean4)")

    print()
    critical = [e for e in errors if e != "lean-dojo"]
    if critical:
        print(f"FAILED: {', '.join(critical)}")
        sys.exit(1)
    if "lean-dojo" in errors:
        print("ALL OK (lean-dojo optional — mock verifier active)")
    else:
        print("ALL OK")
    return 0


if __name__ == "__main__":
    main()
