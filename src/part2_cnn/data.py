"""Préparation des données Fashion-MNIST pour la Partie II (CNN / LeNet).

Conserve 10 000 images d'apprentissage pour la validation (50 000 / 10 000 / 10 000)
et calcule la moyenne et l'écart-type de normalisation exclusivement sur l'ensemble
d'apprentissage afin d'éviter toute fuite de données.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


@dataclass
class FashionDataBundle:
    """Regroupe les DataLoaders, statistiques de normalisation et classes."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_mean: float
    train_std: float
    train_indices: np.ndarray
    val_indices: np.ndarray
    stats: dict[str, Any]
    class_names: list[str]
    sample_images: torch.Tensor
    sample_labels: torch.Tensor


def prepare_fashion_mnist(
    data_dir: str | Path = "data/fashion_mnist",
    val_size: int = 10_000,
    batch_size: int = 128,
    seed: int = 42,
    smoke: bool = False,
    smoke_train_size: int = 256,
    smoke_eval_size: int = 128,
    download: bool = False,
) -> FashionDataBundle:
    """Charge Fashion-MNIST, découpe train/val de manière stratifiée et normalise."""
    root = str(data_dir)
    full_train = datasets.FashionMNIST(root=root, train=True, download=download)
    test_ds_raw = datasets.FashionMNIST(root=root, train=False, download=download)

    # Conversion en float32 dans [0, 1] de forme (N, 1, 28, 28)
    X_full = full_train.data.unsqueeze(1).to(torch.float32) / 255.0
    y_full = full_train.targets.to(torch.long)

    X_test_raw = test_ds_raw.data.unsqueeze(1).to(torch.float32) / 255.0
    y_test = test_ds_raw.targets.to(torch.long)

    all_idx = np.arange(len(y_full))
    y_np = y_full.numpy()

    if smoke:
        # Sous-ensemble stratifié très compact pour validation rapide du pipeline
        sub_idx, _ = train_test_split(
            all_idx,
            train_size=min(smoke_train_size + smoke_eval_size, len(all_idx)),
            stratify=y_np,
            random_state=seed,
        )
        train_idx, val_idx = train_test_split(
            sub_idx,
            test_size=smoke_eval_size,
            stratify=y_np[sub_idx],
            random_state=seed,
        )
        test_sub_idx, _ = train_test_split(
            np.arange(len(y_test)),
            train_size=min(smoke_eval_size, len(y_test)),
            stratify=y_test.numpy(),
            random_state=seed,
        )
        X_test_raw = X_test_raw[test_sub_idx]
        y_test = y_test[test_sub_idx]
    else:
        train_idx, val_idx = train_test_split(
            all_idx,
            test_size=val_size,
            stratify=y_np,
            random_state=seed,
        )

    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    X_train_raw = X_full[train_idx]
    y_train = y_full[train_idx]
    X_val_raw = X_full[val_idx]
    y_val = y_full[val_idx]

    # Statistiques calculées STRICTEMENT sur l'ensemble d'apprentissage
    train_mean = float(X_train_raw.mean().item())
    train_std = float(X_train_raw.std(unbiased=False).item())

    X_train = (X_train_raw - train_mean) / train_std
    X_val = (X_val_raw - train_mean) / train_std
    X_test = (X_test_raw - train_mean) / train_std

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    # Échantillon représentatif de validation (une image par classe si possible)
    sample_idx: list[int] = []
    seen: set[int] = set()
    for i, lbl in enumerate(y_val.tolist()):
        if lbl not in seen:
            sample_idx.append(i)
            seen.add(lbl)
        if len(sample_idx) == len(FASHION_CLASSES):
            break
    sample_images = X_val[sample_idx]
    sample_labels = y_val[sample_idx]

    stats: dict[str, Any] = {
        "smoke": smoke,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "image_shape": [1, 28, 28],
        "num_classes": len(FASHION_CLASSES),
        "train_mean": round(train_mean, 6),
        "train_std": round(train_std, 6),
        "train_class_counts": {str(c): int((y_train == c).sum().item()) for c in range(10)},
        "val_class_counts": {str(c): int((y_val == c).sum().item()) for c in range(10)},
        "test_class_counts": {str(c): int((y_test == c).sum().item()) for c in range(10)},
    }

    return FashionDataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_mean=train_mean,
        train_std=train_std,
        train_indices=train_idx,
        val_indices=val_idx,
        stats=stats,
        class_names=list(FASHION_CLASSES),
        sample_images=sample_images,
        sample_labels=sample_labels,
    )
