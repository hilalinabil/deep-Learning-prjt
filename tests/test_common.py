"""Tests unitaires de la Phase 0 (fondations communes et entraîneur)."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import (
    Trainer,
    assert_same_device,
    classification_metrics,
    compute_perplexity,
    count_parameters,
    cpu,
    load_checkpoint,
    load_config,
    resolve_run_dirs,
    save_checkpoint,
    save_config,
    set_seed,
)


def _make_synthetic_dataset(
    n_samples: int = 128,
    n_features: int = 6,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Construit un problème binaire linéairement séparable synthétique."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, n_features, generator=gen)
    w_true = torch.tensor([1.5, -2.0, 1.0, 0.5, -1.2, 0.8])
    logits = x @ w_true
    y = (logits > 0).long()

    split = int(0.75 * n_samples)
    train_ds = TensorDataset(x[:split], y[:split])
    val_ds = TensorDataset(x[split:], y[split:])
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    return train_loader, val_loader


def _build_small_mlp(in_features: int = 6) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_features, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )


def test_same_seed_gives_same_results_on_cpu(tmp_path: Path) -> None:
    """Deux exécutions avec la même graine sur CPU doivent être identiques."""
    outputs = []
    final_losses = []
    for run_idx in range(2):
        set_seed(42)
        py_val = random.random()
        np_val = float(np.random.rand())
        t_val = float(torch.rand(1).item())

        train_loader, val_loader = _make_synthetic_dataset(seed=42)
        model = _build_small_mlp()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        criterion = nn.CrossEntropyLoss()
        dirs = resolve_run_dirs(tmp_path, f"repro_{run_idx}", smoke=True)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=cpu(),
            run_dirs=dirs,
            config={"seed": 42},
            seed=42,
            smoke=True,
        )
        result = trainer.fit(train_loader, val_loader, epochs=5)
        final_losses.append(result.history[-1]["val_loss"])

        probe = torch.randn(4, 6)
        model.eval()
        with torch.no_grad():
            pred = model(probe)
        outputs.append((py_val, np_val, t_val, pred))

    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1] == outputs[1][1]
    assert outputs[0][2] == outputs[1][2]
    assert torch.equal(outputs[0][3], outputs[1][3])
    assert final_losses[0] == final_losses[1]


def test_trainer_reduces_loss_on_synthetic_problem(tmp_path: Path) -> None:
    """L'entraîneur doit réduire nettement la perte sur un problème synthétique."""
    set_seed(42)
    train_loader, val_loader = _make_synthetic_dataset()
    model = _build_small_mlp()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = nn.CrossEntropyLoss()
    dirs = resolve_run_dirs(tmp_path, "synth", smoke=False)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=cpu(),
        run_dirs=dirs,
        config={"experiment": "synth", "lr": 0.05},
        max_grad_norm=1.0,
        log_step_grads=True,
        seed=42,
    )
    result = trainer.fit(train_loader, val_loader, epochs=15)

    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"] * 0.5
    assert result.history[-1]["val_acc"] > 0.85
    assert result.best_checkpoint_path.exists()
    assert result.metrics_csv_path.exists()
    assert result.config_path.exists()
    assert result.summary_path.exists()
    assert result.summary["num_parameters_trainable"] == count_parameters(model)
    assert result.summary["training_time_sec"] >= 0.0
    assert len(result.step_grad_norms) > 0
    for step in result.step_grad_norms:
        assert step["grad_norm_after_clip"] <= 1.0 + 1e-5


def test_checkpoint_reload_gives_identical_outputs(tmp_path: Path) -> None:
    """Le rechargement du state_dict doit reproduire exactement les sorties."""
    set_seed(42)
    model = _build_small_mlp()
    model.eval()
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(model, ckpt_path)

    x_probe = torch.randn(10, 6)
    with torch.no_grad():
        ref_out = model(x_probe)

    reloaded = _build_small_mlp()
    load_checkpoint(reloaded, ckpt_path, device=cpu())
    with torch.no_grad():
        new_out = reloaded(x_probe)

    assert torch.equal(ref_out, new_out)


def test_smoke_dirs_are_isolated(tmp_path: Path) -> None:
    """Les sorties --smoke doivent être isolées sous outputs/smoke/."""
    dirs = resolve_run_dirs(tmp_path, "exp_a", smoke=True)
    assert "smoke" in dirs.checkpoints.parts
    assert "smoke" in dirs.figures.parts
    assert "smoke" in dirs.tables.parts
    assert "smoke" in dirs.logs.parts


def test_config_roundtrip(tmp_path: Path) -> None:
    """Sauvegarde et rechargement YAML conservent les valeurs."""
    cfg = {"seed": 42, "model": {"hidden": [128, 64]}, "lr": 1e-3}
    path = save_config(cfg, tmp_path / "cfg.yaml")
    assert load_config(path) == cfg


def test_assert_same_device_passes_on_cpu() -> None:
    """assert_same_device accepte un modèle et des tenseurs sur CPU."""
    model = _build_small_mlp().to(cpu())
    x = torch.randn(2, 6, device=cpu())
    assert_same_device(model, x)


def test_classification_metrics_and_perplexity() -> None:
    """Vérifie les calculs manuels d'accuracy, précision, rappel, F1 et perplexité."""
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    m = classification_metrics(y_true, y_pred, average="binary", pos_label=1)
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert math.isclose(m["accuracy"], 3 / 5)
    assert math.isclose(m["precision"], 2 / 3)
    assert math.isclose(m["recall"], 2 / 3)
    assert math.isclose(m["f1"], 2 / 3)

    assert math.isclose(compute_perplexity(math.log(10.0)), 10.0, rel_tol=1e-9)
    assert math.isinf(compute_perplexity(200.0))


def test_early_stopping_triggers(tmp_path: Path) -> None:
    """Vérifie que l'early stopping interrompt l'entraînement lorsque la perte stagne."""
    set_seed(42)
    train_loader, val_loader = _make_synthetic_dataset()
    model = _build_small_mlp()
    # Taux d'apprentissage nul : aucune amélioration après l'époque 1
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    criterion = nn.CrossEntropyLoss()
    dirs = resolve_run_dirs(tmp_path, "early_stop", smoke=True)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=cpu(),
        run_dirs=dirs,
        early_stopping_patience=2,
        monitor="val_loss",
        mode="min",
        smoke=True,
    )
    result = trainer.fit(train_loader, val_loader, epochs=10)
    assert result.summary["epochs_completed"] == 3
    assert result.summary["best_epoch"] == 1
