"""Gestion de la reproductibilité pour Python, NumPy et PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fixe la graine aléatoire pour assurer la reproductibilité des expériences.

    Args:
        seed: Valeur entière de la graine aléatoire (42 par défaut).
        deterministic: Si True, active les options déterministes de cuDNN.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
