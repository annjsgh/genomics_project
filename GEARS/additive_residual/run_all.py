"""Prepare all splits, fit all methods, then unlock final test evaluation/reporting."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    for script in ["prepare.py", "train.py", "test_protocol.py", "evaluate.py", "report.py"]:
        print(f"=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(HERE / script)], check=True)
