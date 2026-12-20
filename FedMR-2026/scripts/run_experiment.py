from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import random
import numpy as np
import torch
from fedmr_2026.config import CONFIG, SEED
from fedmr_2026.experiment import main


def run():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    main()


if __name__ == "__main__":
    run()
