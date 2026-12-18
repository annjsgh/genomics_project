
import subprocess
import sys
from pathlib import Path

# Directory containing this script
BASE_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = BASE_DIR / "train.py"

# Split seeds to run
# SEEDS = [1, 2, 3]
SEEDS = [4, 5]

# Models to run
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

            # Launch each experiment in a separate Python process.
            # Wait for completion before starting the next experiment.
            # Stop immediately on failure to avoid producing invalid subsequent results.
            subprocess.run(
                command,
                cwd=BASE_DIR,
                check=True
            )

    print("\nAll experiments completed!")

if __name__ == "__main__":
    main()
