"""Train GEARS, Set Transformer residual and MLP residual on splits 1–5."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    env = dict(os.environ, PYTHONHASHSEED="0")
    for seed in range(1, 6):
        for method in ["baseline", "residual_sum", "sum_mlp"]:
            subprocess.run([sys.executable, "-u", str(HERE / method / "train.py"),
                            "--seed", str(seed), "--epochs", str(args.epochs),
                            "--device", args.device], check=True, env=env)
    subprocess.run([sys.executable, str(HERE / "compare.py")], check=True, env=env)
