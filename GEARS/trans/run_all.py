"""Run both methods sequentially on the existing splits 1 through 5."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    for seed in range(1, 6):
        for method in ["residual_sum", "sum_mlp"]:
            subprocess.run([sys.executable, "-u", str(HERE / method / "train.py"),
                            "--seed", str(seed)], check=True)
    subprocess.run([sys.executable, str(HERE / "compare.py")], check=True)
