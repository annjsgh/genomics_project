"""Train this adapter on one existing GEARS split."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from GEARS.interim_try.trans_frozen.common import run
from GEARS.interim_try.trans_frozen.residual_sum.model import Adapter

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(1, 6), required=True)
    args = parser.parse_args()
    run("residual_sum", Adapter, args.seed)
