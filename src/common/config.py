"""Chargement/sauvegarde de configurations YAML, journaux et checkpoints."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn


@dataclass(frozen=True)
class RunDirs:
    """Répertoires de sortie associés à une exécution expérimentale."""

    checkpoints: Path
    figures: Path
    tables: Path
    logs: Path

    def create(self) -> None:
        """Crée l'ensemble des répertoires si nécessaire."""
        for folder in (self.checkpoints, self.figures, self.tables, self.logs):
            folder.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> dict[str, Any]:
    """Charge un fichier de configuration YAML."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"La configuration {cfg_path} doit être un dictionnaire YAML.")
    return data


def save_config(config: dict[str, Any], path: str | Path) -> Path:
    """Enregistre une configuration au format YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    return out_path


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Enregistre un dictionnaire sérialisable au format JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return out_path


def save_metrics_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Écrit l'historique des métriques par époque dans un fichier CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return out_path
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def resolve_run_dirs(
    base_dir: str | Path = "outputs",
    experiment_name: str = "default",
    smoke: bool = False,
) -> RunDirs:
    """Construit les chemins de sortie en isolant les exécutions ``--smoke``.

    Les sorties smoke sont systématiquement rangées sous ``outputs/smoke/`` afin
    qu'elles ne se mélangent jamais avec les résultats destinés au rapport.
    """
    root = Path(base_dir)
    if smoke:
        smoke_root = root / "smoke" / experiment_name
        dirs = RunDirs(
            checkpoints=smoke_root / "checkpoints",
            figures=smoke_root / "figures",
            tables=smoke_root / "tables",
            logs=smoke_root / "logs",
        )
    else:
        dirs = RunDirs(
            checkpoints=root / "checkpoints" / experiment_name,
            figures=root / "figures" / experiment_name,
            tables=root / "tables" / experiment_name,
            logs=root / "logs" / experiment_name,
        )
    dirs.create()
    return dirs


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Compte le nombre de paramètres scalaires d'un module PyTorch.

    Pour les couches ``Lazy*``, un passage avant factice doit être effectué
    avant d'appeler cette fonction.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(model: nn.Module, path: str | Path) -> Path:
    """Sauvegarde uniquement le ``state_dict()`` d'un modèle PyTorch."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    return out_path


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Recharge un ``state_dict()`` dans une instance déjà construite du modèle.

    Le modèle est déplacé sur ``device`` et basculé en mode évaluation (``eval()``).
    """
    ckpt_path = Path(path)
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
