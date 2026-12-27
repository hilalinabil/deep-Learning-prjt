"""Implémentations manuelles des opérations convolutionnelles et de pooling.

Reprend les définitions, notations et exemples numériques de la fiche de synthèse
CNN : ``corr2d``, ``corr2d_multi_in``, ``corr2d_multi_in_out``,
``corr2d_multi_in_out_1x1`` et ``pool2d``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _to_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    """Convertit un entier ou un couple en paire ``(hauteur, largeur)``."""
    if isinstance(value, int):
        return (value, value)
    if len(value) != 2:
        raise ValueError(f"Attendu un entier ou un couple, reçu : {value!r}.")
    return (int(value[0]), int(value[1]))


def conv_output_size(
    n: int,
    k: int,
    p: int = 0,
    s: int = 1,
) -> int:
    """Calcule la taille spatiale de sortie : ``floor((n - k + 2p) / s) + 1``."""
    if s <= 0:
        raise ValueError(f"Le stride doit être strictement positif, reçu : {s}.")
    return math.floor((n - k + 2 * p) / s) + 1


def corr2d(
    X: torch.Tensor,
    K: torch.Tensor,
    padding: int | tuple[int, int] = 0,
    stride: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Corrélation croisée 2D manuelle entre ``X (H, W)`` et ``K (kh, kw)``."""
    if X.ndim != 2 or K.ndim != 2:
        raise ValueError("corr2d attend deux tenseurs 2D (X et K).")

    p_h, p_w = _to_pair(padding)
    s_h, s_w = _to_pair(stride)
    k_h, k_w = K.shape

    if p_h > 0 or p_w > 0:
        X_pad = torch.zeros(
            (X.shape[0] + 2 * p_h, X.shape[1] + 2 * p_w),
            dtype=X.dtype,
            device=X.device,
        )
        X_pad[p_h : p_h + X.shape[0], p_w : p_w + X.shape[1]] = X
    else:
        X_pad = X

    out_h = conv_output_size(X.shape[0], k_h, p_h, s_h)
    out_w = conv_output_size(X.shape[1], k_w, p_w, s_w)
    if out_h <= 0 or out_w <= 0:
        raise ValueError("Dimensions de sortie invalides pour cette corrélation croisée.")

    Y = torch.zeros((out_h, out_w), dtype=X.dtype, device=X.device)
    for i in range(out_h):
        for j in range(out_w):
            row = i * s_h
            col = j * s_w
            region = X_pad[row : row + k_h, col : col + k_w]
            Y[i, j] = (region * K).sum()
    return Y


def corr2d_multi_in(
    X: torch.Tensor,
    K: torch.Tensor,
    padding: int | tuple[int, int] = 0,
    stride: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Corrélation croisée 2D multi-canaux en entrée : ``sum_c (X_c * K_c)``."""
    if X.ndim != 3 or K.ndim != 3:
        raise ValueError("corr2d_multi_in attend des tenseurs 3D (C_in, H, W) et (C_in, kh, kw).")
    if X.shape[0] != K.shape[0]:
        raise ValueError(f"Nombre de canaux incompatible : X={X.shape[0]}, K={K.shape[0]}.")
    return sum(corr2d(x_c, k_c, padding=padding, stride=stride) for x_c, k_c in zip(X, K))


def corr2d_multi_in_out(
    X: torch.Tensor,
    K: torch.Tensor,
    padding: int | tuple[int, int] = 0,
    stride: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Corrélation croisée 2D multi-canaux entrée/sortie : ``(C_out, H_out, W_out)``."""
    if K.ndim != 4:
        raise ValueError("corr2d_multi_in_out attend K de forme (C_out, C_in, kh, kw).")
    return torch.stack(
        [corr2d_multi_in(X, k_out, padding=padding, stride=stride) for k_out in K],
        dim=0,
    )


def corr2d_multi_in_out_1x1(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Convolution 1x1 formulée comme une multiplication matricielle sur les canaux."""
    if X.ndim != 3 or K.ndim != 4 or K.shape[2:] != (1, 1):
        raise ValueError("Attend X=(C_in, H, W) et K=(C_out, C_in, 1, 1).")
    c_i, h, w = X.shape
    c_o = K.shape[0]
    X_flat = X.reshape((c_i, h * w))
    K_mat = K.reshape((c_o, c_i))
    Y = torch.matmul(K_mat, X_flat)
    return Y.reshape((c_o, h, w))


def pool2d(
    X: torch.Tensor,
    pool_size: int | tuple[int, int],
    mode: str = "max",
    padding: int | tuple[int, int] = 0,
    stride: int | tuple[int, int] | None = None,
) -> torch.Tensor:
    """Pooling 2D manuel (``mode='max'`` ou ``'avg'``).

    Par défaut, lorsque ``stride`` vaut ``None``, le pas est fixé à 1 afin de
    reproduire l'exemple exact de la fiche de synthèse CNN (Section 6.2 et 6.4).
    """
    if X.ndim != 2:
        raise ValueError("pool2d attend une matrice 2D (H, W).")
    p_kh, p_kw = _to_pair(pool_size)
    pad_h, pad_w = _to_pair(padding)
    s_h, s_w = (1, 1) if stride is None else _to_pair(stride)

    if pad_h > 0 or pad_w > 0:
        fill_val = float("-inf") if mode == "max" else 0.0
        X_pad = torch.full(
            (X.shape[0] + 2 * pad_h, X.shape[1] + 2 * pad_w),
            fill_value=fill_val,
            dtype=X.dtype,
            device=X.device,
        )
        X_pad[pad_h : pad_h + X.shape[0], pad_w : pad_w + X.shape[1]] = X
    else:
        X_pad = X

    out_h = conv_output_size(X.shape[0], p_kh, pad_h, s_h)
    out_w = conv_output_size(X.shape[1], p_kw, pad_w, s_w)
    Y = torch.zeros((out_h, out_w), dtype=X.dtype, device=X.device)

    for i in range(out_h):
        for j in range(out_w):
            row = i * s_h
            col = j * s_w
            region = X_pad[row : row + p_kh, col : col + p_kw]
            if mode == "max":
                Y[i, j] = region.max()
            elif mode == "avg":
                Y[i, j] = region.mean()
            else:
                raise ValueError("mode doit être 'max' ou 'avg'.")
    return Y


def verify_manual_ops_against_pytorch(seed: int = 42) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Exécute les calculs manuels du cours et vérifie l'accord avec PyTorch."""
    torch.manual_seed(seed)

    # 1. Exemples numériques exacts de la fiche de synthèse
    X_ex = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    K_ex = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    corr_ex = corr2d(X_ex, K_ex)
    maxp_ex = pool2d(X_ex, (2, 2), mode="max", stride=1)
    avgp_ex = pool2d(X_ex, (2, 2), mode="avg", stride=1)

    # 2. Détection de contours (bande noire sur fond blanc, K = [[1, -1]])
    X_edge = torch.ones((6, 8))
    X_edge[:, 2:6] = 0.0
    K_edge = torch.tensor([[1.0, -1.0]])
    Y_edge = corr2d(X_edge, K_edge)

    # 3. Comparaisons sur tenseurs aléatoires contre PyTorch
    rows: list[dict[str, Any]] = []

    X_rand = torch.randn(10, 12)
    K_rand = torch.randn(3, 3)
    y_m = corr2d(X_rand, K_rand, padding=1, stride=2)
    y_t = F.conv2d(X_rand.unsqueeze(0).unsqueeze(0), K_rand.unsqueeze(0).unsqueeze(0), padding=1, stride=2).squeeze()
    diff = float((y_m - y_t).abs().max().item())
    rows.append({"operation": "corr2d (p=1, s=2)", "output_shape": list(y_m.shape), "max_abs_diff": diff, "match": diff < 1e-5})

    X_mc = torch.randn(3, 9, 9)
    K_mc = torch.randn(4, 3, 3, 3)
    y_mc_m = corr2d_multi_in_out(X_mc, K_mc, padding=1, stride=1)
    y_mc_t = F.conv2d(X_mc.unsqueeze(0), K_mc, padding=1, stride=1).squeeze(0)
    diff = float((y_mc_m - y_mc_t).abs().max().item())
    rows.append({"operation": "corr2d_multi_in_out (3->4, 3x3)", "output_shape": list(y_mc_m.shape), "max_abs_diff": diff, "match": diff < 1e-5})

    K_1x1 = torch.randn(5, 3, 1, 1)
    y_1x1_m = corr2d_multi_in_out_1x1(X_mc, K_1x1)
    y_1x1_t = F.conv2d(X_mc.unsqueeze(0), K_1x1).squeeze(0)
    diff = float((y_1x1_m - y_1x1_t).abs().max().item())
    rows.append({"operation": "corr2d_multi_in_out_1x1 (3->5)", "output_shape": list(y_1x1_m.shape), "max_abs_diff": diff, "match": diff < 1e-5})

    X_pool = torch.randn(8, 8)
    y_max_m = pool2d(X_pool, (2, 2), mode="max", stride=2)
    y_max_t = F.max_pool2d(X_pool.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2).squeeze()
    diff = float((y_max_m - y_max_t).abs().max().item())
    rows.append({"operation": "max_pool2d (2x2, s=2)", "output_shape": list(y_max_m.shape), "max_abs_diff": diff, "match": diff < 1e-6})

    y_avg_m = pool2d(X_pool, (2, 2), mode="avg", stride=2)
    y_avg_t = F.avg_pool2d(X_pool.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2).squeeze()
    diff = float((y_avg_m - y_avg_t).abs().max().item())
    rows.append({"operation": "avg_pool2d (2x2, s=2)", "output_shape": list(y_avg_m.shape), "max_abs_diff": diff, "match": diff < 1e-6})

    # 4. Vérifications dimensionnelles (LeNet + ablations)
    dim_checks = [
        ("LeNet Conv1", 28, 5, 2, 1),
        ("LeNet AvgPool1", 28, 2, 0, 2),
        ("LeNet Conv2", 14, 5, 0, 1),
        ("LeNet AvgPool2", 10, 2, 0, 2),
        ("Ablation p1=0 Conv1", 28, 5, 0, 1),
        ("Ablation s1=2 Conv1", 28, 5, 2, 2),
        ("Fiche Ex 8x8 k=3 p=1 s=1", 8, 3, 1, 1),
        ("Fiche Ex 8x8 k=3 p=1 s=2", 8, 3, 1, 2),
    ]
    dim_results = []
    for label, n, k, p, s in dim_checks:
        pred_dim = conv_output_size(n, k, p, s)
        dummy = torch.zeros(1, 1, n, n)
        wt = torch.zeros(1, 1, k, k)
        actual = int(F.conv2d(dummy, wt, padding=p, stride=s).shape[-1])
        dim_results.append(
            {"label": label, "n": n, "k": k, "p": p, "s": s, "formula": pred_dim, "pytorch": actual, "match": pred_dim == actual}
        )

    worked = {
        "example_input": X_ex.tolist(),
        "example_kernel": K_ex.tolist(),
        "corr2d_result": corr_ex.tolist(),
        "max_pool_2x2_result": maxp_ex.tolist(),
        "avg_pool_2x2_result": avgp_ex.tolist(),
        "edge_input": X_edge.tolist(),
        "edge_kernel": K_edge.tolist(),
        "edge_output": Y_edge.tolist(),
        "dimension_checks": dim_results,
    }
    return worked, rows
