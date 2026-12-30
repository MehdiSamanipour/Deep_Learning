import sys
from pathlib import Path

import torch
import torchvision


def main():
    print("=" * 60)
    print("BDD100K Low-Light Project - Environment Check")
    print("=" * 60)

    print(f"Python:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")

    print()

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        device = torch.device("cuda")

        print(f"GPU: {torch.cuda.get_device_name(0)}")

        properties = torch.cuda.get_device_properties(0)

        vram_gb = properties.total_memory / (1024**3)

        print(f"VRAM: {vram_gb:.2f} GiB")

        # Small GPU computation test
        x = torch.randn(1000, 1000, device=device)
        y = x @ x

        print(f"Tensor device: {y.device}")

    else:
        print("WARNING: CUDA is not available.")

    project_root = Path(__file__).resolve().parent.parent

    print()
    print(f"Project root: {project_root}")

    expected_dirs = [
        "src",
        "configs",
        "outputs",
        "results",
    ]

    print()
    print("Project structure:")

    for directory in expected_dirs:
        path = project_root / directory

        status = "OK" if path.exists() else "MISSING"

        print(f"{directory:12s}: {status}")

    print()
    print("=" * 60)
    print("Training and final evaluation require the BDD100K images and annotations.")
    print("Environment check completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
