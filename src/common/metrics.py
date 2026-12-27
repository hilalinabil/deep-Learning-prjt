"""Fonctions de calcul de métriques communes (classification et langage)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _confusion_matrix_np(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int | None = None,
) -> np.ndarray:
    """Calcule la matrice de confusion sans dépendance externe obligatoire."""
    if num_classes is None:
        max_label = int(max(y_true.max(initial=0), y_pred.max(initial=0)))
        num_classes = max_label + 1
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    average: str = "binary",
    pos_label: int = 1,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Calcule accuracy, précision, rappel, F1-score et matrice de confusion.

    Args:
        y_true: Étiquettes réelles entières.
        y_pred: Étiquettes prédites entières.
        average: ``"binary"``, ``"macro"`` ou ``"weighted"``.
        pos_label: Classe positive utilisée lorsque ``average="binary"``.
        num_classes: Nombre total de classes (inféré si ``None``).

    Returns:
        Dictionnaire contenant les métriques scalaires et ``confusion_matrix``.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Tailles incompatibles : y_true={yt.shape}, y_pred={yp.shape}.")
    if yt.size == 0:
        raise ValueError("Impossible de calculer des métriques sur un tableau vide.")

    if num_classes is None:
        max_label = int(max(yt.max(), yp.max()))
        num_classes = max(2, max_label + 1) if average == "binary" else max_label + 1

    cm = _confusion_matrix_np(yt, yp, num_classes=num_classes)
    accuracy = float(np.trace(cm) / cm.sum())

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.float64)

    prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_c = np.divide(
        2.0 * prec_c * rec_c,
        prec_c + rec_c,
        out=np.zeros_like(tp),
        where=(prec_c + rec_c) > 0,
    )

    if average == "binary":
        precision = float(prec_c[pos_label])
        recall = float(rec_c[pos_label])
        f1 = float(f1_c[pos_label])
    elif average == "macro":
        precision = float(prec_c.mean())
        recall = float(rec_c.mean())
        f1 = float(f1_c.mean())
    elif average == "weighted":
        total = support.sum()
        weights = support / total if total > 0 else np.zeros_like(support)
        precision = float(np.sum(weights * prec_c))
        recall = float(np.sum(weights * rec_c))
        f1 = float(np.sum(weights * f1_c))
    else:
        raise ValueError(f"Mode average non supporté : {average!r}.")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
    }


def compute_perplexity(avg_nll: float) -> float:
    """Calcule la perplexité PPL = exp(perte d'entropie croisée moyenne)."""
    if avg_nll > 100.0:
        return float("inf")
    return float(math.exp(avg_nll))
