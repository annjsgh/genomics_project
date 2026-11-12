
import subprocess
import sys
from pathlib import Path

# 当前脚本所在目录
BASE_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = BASE_DIR / "train.py"

# 要运行的随机划分
# SEEDS = [1, 2, 3]
SEEDS = [4, 5]

# 要运行的模型
MODELS = ["gears", "no_perturb"]

def main():
    for seed in SEEDS:
        for model in MODELS:
            print(
                f"\n========== Seed {seed} | {model} ==========",
                flush=True
            )

            command = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--seed", str(seed),
                "--model", model,
                "--device", "0",
                "--go_num_workers", "4",
            ]

            # 每次启动一个独立的 Python 进程。
            # 必须等本次实验结束后，才开始下一次。
            # 当前实验报错时立即停止，避免继续产生无效结果。
            subprocess.run(
                command,
                cwd=BASE_DIR,
                check=True
            )

    print("\n所有实验已完成！")

if __name__ == "__main__":
    main()
