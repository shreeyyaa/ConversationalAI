"""Preflight check for QLoRA training on a Kaggle GPU notebook.

Prints Python/PyTorch/CUDA/GPU details and whether torch>=2.6 is satisfied.
Does not install packages, download models, or start training.

Usage (Kaggle notebook cell):  !python training/kaggle_preflight.py
"""

import platform
import re
import sys

MIN_TORCH = (2, 6)


def parse_version(version: str) -> tuple:
    """Return (major, minor) from strings like '2.6.0+cu124'."""
    match = re.match(r"(\d+)\.(\d+)", version)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def main() -> int:
    ok = True

    print(f"Python version      : {platform.python_version()} ({sys.executable})")

    try:
        import torch
    except ImportError:
        print("PyTorch version     : NOT INSTALLED")
        print(f"torch>={MIN_TORCH[0]}.{MIN_TORCH[1]} check    : FAIL")
        return 1

    print(f"PyTorch version     : {torch.__version__}")

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available      : {cuda_ok}")
    print(f"CUDA version        : {torch.version.cuda or 'n/a (CPU-only build)'}")

    if cuda_ok:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / 1024**3
            print(f"GPU {i}               : {props.name}, {vram_gb:.1f} GB VRAM")
    else:
        print("GPU                 : none detected (enable a GPU accelerator)")
        ok = False

    torch_ok = parse_version(torch.__version__) >= MIN_TORCH
    print(f"torch>={MIN_TORCH[0]}.{MIN_TORCH[1]} check    : {'PASS' if torch_ok else 'FAIL'}")
    ok = ok and torch_ok

    print()
    print("RESULT: READY" if ok else "RESULT: NOT READY - see FAIL/none items above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
