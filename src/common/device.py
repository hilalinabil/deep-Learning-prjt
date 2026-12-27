"""Sélection et vérification du périphérique de calcul (CPU / GPU).

Reprend les utilitaires présentés dans la fiche de synthèse MLP et PyTorch :
``cpu()``, ``gpu(i)``, ``num_gpus()`` et ``try_gpu(i)``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def cpu() -> torch.device:
    """Retourne le périphérique CPU."""
    return torch.device("cpu")


def gpu(i: int = 0) -> torch.device:
    """Retourne le périphérique CUDA d'indice ``i``."""
    return torch.device(f"cuda:{i}")


def num_gpus() -> int:
    """Retourne le nombre de GPU CUDA disponibles."""
    return torch.cuda.device_count()


def try_gpu(i: int = 0) -> torch.device:
    """Retourne le GPU ``i`` s'il existe, sinon le CPU."""
    if num_gpus() >= i + 1:
        return gpu(i)
    return cpu()


def get_device(preferred: str = "auto") -> torch.device:
    """Résout le périphérique à partir d'une préférence de configuration.

    Args:
        preferred: ``"auto"``, ``"cpu"``, ``"cuda"`` ou ``"cuda:<index>"``.

    Returns:
        L'objet ``torch.device`` retenu.
    """
    pref = preferred.lower()
    if pref == "auto":
        return try_gpu(0)
    if pref == "cpu":
        return cpu()
    if pref == "cuda":
        return gpu(0) if torch.cuda.is_available() else cpu()
    if pref.startswith("cuda:"):
        idx = int(pref.split(":", maxsplit=1)[1])
        return try_gpu(idx)
    raise ValueError(f"Périphérique non reconnu : {preferred!r}")


def device_info(device: torch.device) -> dict[str, Any]:
    """Construit un résumé descriptif du périphérique actif."""
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": num_gpus(),
        "torch_version": torch.__version__,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mb"] = round(props.total_memory / (1024**2), 1)
    return info


def assert_same_device(model: nn.Module, *tensors: torch.Tensor) -> None:
    """Vérifie que les paramètres du modèle et les tenseurs partagent le même device.

    Lève une ``RuntimeError`` explicite en cas d'incohérence.
    """
    params = list(model.parameters())
    if not params:
        return
    model_device = params[0].device
    for name, param in model.named_parameters():
        if param.device != model_device:
            raise RuntimeError(
                f"Incohérence interne : paramètre {name!r} sur {param.device}, "
                f"attendu sur {model_device}."
            )
    for idx, tensor in enumerate(tensors):
        if tensor.device != model_device:
            raise RuntimeError(
                f"Incohérence modèle/données : tenseur #{idx} sur {tensor.device}, "
                f"modèle sur {model_device}."
            )
