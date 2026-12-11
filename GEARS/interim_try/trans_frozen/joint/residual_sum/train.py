"""Train one simulation split from scratch with the original GEARS loss."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from GEARS.interim_try.trans_frozen.joint.common import arguments, run
from GEARS.interim_try.trans_frozen.joint.residual_sum.model import Adapter

if __name__ == "__main__":
    run("residual_sum", Adapter, arguments())
