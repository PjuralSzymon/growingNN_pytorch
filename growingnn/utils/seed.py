"""Global RNG seeding for GrowingNN training and search."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, PyTorch, and CUDA for one algorithm run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def own_random_numbers() -> Iterator[None]:
    """What runs inside can seed and use Python, NumPy, PyTorch and CUDA random numbers; afterwards all of them go on
    as if it had not run."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
