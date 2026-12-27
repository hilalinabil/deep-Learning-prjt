"""Tests unitaires de la Partie I — MLP sur données tabulaires."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.common import cpu, load_checkpoint, save_checkpoint, set_seed
from src.part1_mlp.data import prepare_adult_data, preprocess_splits, split_indices_stratified
from src.part1_mlp.models import (
    MLP,
    apply_initialization,
    build_mlp_sequential,
    copy_linear_weights,
    diagnose_symmetry,
    inspect_model_parameters,
)


def _make_synthetic_adult_frame(n_rows: int = 200, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Génère un jeu tabulaire synthétique de même structure qu'Adult Income."""
    rng = np.random.default_rng(seed)
    ages = rng.integers(18, 70, size=n_rows).astype(float)
    hours = rng.integers(20, 60, size=n_rows).astype(float)
    workclass = rng.choice(["Private", "Self-emp", "Gov", "?"], size=n_rows, p=[0.6, 0.15, 0.15, 0.1])
    education = rng.choice(["HS-grad", "Bachelors", "Masters"], size=n_rows)

    # Insertion volontaire de NaN
    ages[0] = np.nan
    hours[5] = np.nan
    workclass_s = pd.Series(workclass, dtype="object")
    workclass_s.iloc[3] = np.nan

    df = pd.DataFrame(
        {
            "age": ages,
            "hours-per-week": hours,
            "workclass": workclass_s,
            "education": pd.Series(education, dtype="object"),
        }
    )
    score = (np.nan_to_num(ages, nan=40.0) > 42).astype(int) + (
        np.nan_to_num(hours, nan=40.0) > 45
    ).astype(int)
    y = ((score + (education == "Masters").astype(int)) >= 2).astype(np.int64)
    return df, y


def test_mlp_output_shapes_and_equivalence() -> None:
    """Les deux versions du MLP ont la forme (B, 2) et sont identiques à poids égaux."""
    set_seed(42)
    seq_model = build_mlp_sequential(input_dim=12, hidden_dims=(128, 64), dropout=0.2, num_classes=2)
    custom_model = MLP(input_dim=12, hidden_dims=(128, 64), dropout=0.2, num_classes=2)
    copy_linear_weights(seq_model, custom_model)

    seq_model.eval()
    custom_model.eval()
    x = torch.randn(16, 12)
    with torch.no_grad():
        y_seq = seq_model(x)
        y_custom = custom_model(x)

    assert y_seq.shape == (16, 2)
    assert y_custom.shape == (16, 2)
    assert torch.equal(y_seq, y_custom)


def test_no_nan_after_preprocessing_and_disjoint_splits() -> None:
    """Aucun NaN après prétraitement et indices de splits strictement disjoints."""
    df, y = _make_synthetic_adult_frame(n_rows=300, seed=42)
    bundle = prepare_adult_data(raw_data=(df, y), batch_size=32, seed=42)

    for arr in (bundle.X_train, bundle.X_val, bundle.X_test):
        assert np.isfinite(arr).all()
        assert not np.isnan(arr).any()

    s_tr = set(bundle.train_indices.tolist())
    s_va = set(bundle.val_indices.tolist())
    s_te = set(bundle.test_indices.tolist())

    assert s_tr.isdisjoint(s_va)
    assert s_tr.isdisjoint(s_te)
    assert s_va.isdisjoint(s_te)
    assert len(s_tr) + len(s_va) + len(s_te) == len(y)

    # Vérification approximative de la stratification 70 / 15 / 15
    pos_global = float(y.mean())
    for split_y in (bundle.y_train, bundle.y_val, bundle.y_test):
        assert abs(float(split_y.mean()) - pos_global) < 0.05


def test_preprocessing_fits_on_train_only() -> None:
    """Des valeurs extrêmes dans le test ne doivent pas modifier le scaler ajusté sur train."""
    df_base, y = _make_synthetic_adult_frame(n_rows=200, seed=7)
    tr, va, te = split_indices_stratified(y, 0.70, 0.15, 0.15, seed=7)

    df_extreme = df_base.copy()
    df_extreme.iloc[te, df_extreme.columns.get_loc("age")] = 1_000_000.0
    df_extreme.iloc[te, df_extreme.columns.get_loc("workclass")] = "UNSEEN_CATEGORY"

    X_tr_1, X_va_1, _, *_ = preprocess_splits(df_base, y, tr, va, te)
    X_tr_2, X_va_2, X_te_2, *_ = preprocess_splits(df_extreme, y, tr, va, te)

    assert np.allclose(X_tr_1, X_tr_2)
    assert np.allclose(X_va_1, X_va_2)
    assert np.isfinite(X_te_2).all()


def test_initializations_produce_expected_values() -> None:
    """Vérifie gaussienne, constante (symétrie) et Xavier (bornes et biais nuls)."""
    input_dim = 100
    hidden = (128, 64)

    # Constante
    m_const = MLP(input_dim=input_dim, hidden_dims=hidden, dropout=0.0)
    apply_initialization(m_const, strategy="constant", constant_value=1.0)
    for layer in (*m_const.hidden_layers, m_const.output):
        assert torch.all(layer.weight == 1.0)
        assert torch.all(layer.bias == 0.0)

    # Gaussienne (std=0.01)
    set_seed(42)
    m_norm = MLP(input_dim=input_dim, hidden_dims=hidden, dropout=0.0)
    apply_initialization(m_norm, strategy="normal", normal_std=0.01)
    w0 = m_norm.hidden_layers[0].weight.detach()
    assert abs(float(w0.mean().item())) < 2e-3
    assert abs(float(w0.std().item()) - 0.01) < 2e-3
    assert torch.all(m_norm.hidden_layers[0].bias == 0.0)

    # Xavier uniforme : bornes [-limit, +limit] avec limit = sqrt(6 / (fan_in + fan_out))
    set_seed(42)
    m_xavier = MLP(input_dim=input_dim, hidden_dims=hidden, dropout=0.0)
    apply_initialization(m_xavier, strategy="xavier")
    wx = m_xavier.hidden_layers[0].weight.detach()
    limit = math.sqrt(6.0 / (input_dim + hidden[0]))
    assert float(wx.max().item()) <= limit + 1e-6
    assert float(wx.min().item()) >= -limit - 1e-6
    assert abs(float(wx.std().item()) - (limit / math.sqrt(3.0))) < 0.02
    assert torch.all(m_xavier.hidden_layers[0].bias == 0.0)

    # Symétrie stricte des gradients sous initialisation constante (sans dropout)
    x = torch.randn(16, input_dim)
    y = torch.randint(0, 2, (16,))
    diag_const = diagnose_symmetry(input_dim, "constant", x, y, hidden_dims=hidden)
    diag_xavier = diagnose_symmetry(input_dim, "xavier", x, y, hidden_dims=hidden)
    assert diag_const["weight_max_row_diff"] == 0.0
    assert diag_const["grad_max_row_diff"] == 0.0
    assert diag_xavier["grad_max_row_diff"] > 0.0


def test_mlp_can_overfit_single_small_batch() -> None:
    """Le MLP doit pouvoir surapprendre parfaitement un petit mini-lot."""
    set_seed(42)
    x = torch.randn(16, 10)
    y = torch.tensor([0, 1] * 8, dtype=torch.long)

    model = MLP(input_dim=10, hidden_dims=(128, 64), dropout=0.0, num_classes=2)
    apply_initialization(model, strategy="xavier")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    losses = []
    for _ in range(80):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        acc = float((model(x).argmax(dim=-1) == y).float().mean().item())

    assert losses[-1] < 0.02
    assert acc == 1.0


def test_parameter_inspection_and_reload_equivalence(tmp_path: Path) -> None:
    """L'inspection des paramètres et le rechargement state_dict fonctionnent."""
    set_seed(42)
    model = MLP(input_dim=8, hidden_dims=(16, 8), dropout=0.1, num_classes=2)
    info = inspect_model_parameters(model)
    expected_params = (8 * 16 + 16) + (16 * 8 + 8) + (8 * 2 + 2)
    assert info["total_parameters"] == expected_params
    assert len(info["named_parameters"]) == len(info["state_dict_entries"]) == 6

    ckpt = tmp_path / "mlp.pt"
    model.eval()
    save_checkpoint(model, ckpt)

    reloaded = MLP(input_dim=8, hidden_dims=(16, 8), dropout=0.1, num_classes=2)
    load_checkpoint(reloaded, ckpt, device=cpu())

    x = torch.randn(10, 8)
    with torch.no_grad():
        assert torch.equal(model(x), reloaded(x))
