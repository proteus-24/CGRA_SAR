from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_checkpoint(path: str | Path, map_location: str | torch.device = 'cpu') -> Dict:
    return torch.load(Path(path), map_location=map_location)


def configure_torch_threads(max_threads: int = 1) -> None:
    # In some environments PyTorch can become sluggish with many CPU threads for
    # tiny models / small batch sizes, so we cap them conservatively.
    torch.set_num_threads(max_threads)
    if hasattr(torch, 'set_num_interop_threads'):
        torch.set_num_interop_threads(max_threads)
    os.environ.setdefault('OMP_NUM_THREADS', str(max_threads))
    os.environ.setdefault('MKL_NUM_THREADS', str(max_threads))
