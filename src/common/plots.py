"""Fonctions utilitaires de visualisation (séparées de l'entraîneur)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(
    history: list[dict[str, Any]],
    output_path: str | Path,
    title: str = "Courbes d'apprentissage",
    metric_key: str = "acc",
    metric_label: str = "Exactitude",
) -> Path:
    """Trace la perte et une métrique optionnelle (entraînement vs validation)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]
    has_metric = f"train_{metric_key}" in history[0]
    ncols = 2 if has_metric else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.2))
    if ncols == 1:
        axes = [axes]

    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Entraînement")
    if "val_loss" in history[0]:
        axes[0].plot(epochs, [r["val_loss"] for r in history], label="Validation")
    axes[0].set_title(f"{title} — Perte")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if has_metric:
        axes[1].plot(epochs, [r[f"train_{metric_key}"] for r in history], label="Entraînement")
        if f"val_{metric_key}" in history[0]:
            axes[1].plot(epochs, [r[f"val_{metric_key}"] for r in history], label="Validation")
        axes[1].set_title(f"{title} — {metric_label}")
        axes[1].set_xlabel("Époque")
        axes[1].set_ylabel(metric_label)
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    output_path: str | Path,
    title: str = "Matrice de confusion",
) -> Path:
    """Trace et sauvegarde une matrice de confusion annotée."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, f"{arr[i, j]}", ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
