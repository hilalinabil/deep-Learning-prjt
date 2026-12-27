"""Entraîneur générique PyTorch (early stopping, clipping, suivi des gradients).

Cet entraîneur ne trace aucune figure afin de respecter la séparation stricte
des responsabilités : configuration -> données -> modèles -> entraînement -> évaluation.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.common.config import (
    RunDirs,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    save_config,
    save_json,
    save_metrics_csv,
)
from src.common.device import assert_same_device, device_info


def _compute_total_grad_norm(parameters: Iterable[nn.Parameter]) -> float:
    """Calcule la norme L2 globale des gradients courants."""
    total_sq = 0.0
    for param in parameters:
        if param.grad is not None:
            param_norm = float(param.grad.detach().data.norm(2).item())
            total_sq += param_norm * param_norm
    return math.sqrt(total_sq)


def _move_to_device(item: Any, device: torch.device) -> Any:
    """Déplace récursivement les tenseurs d'un mini-lot vers ``device``."""
    if isinstance(item, torch.Tensor):
        return item.to(device)
    if isinstance(item, (list, tuple)):
        return type(item)(_move_to_device(x, device) for x in item)
    if isinstance(item, dict):
        return {k: _move_to_device(v, device) for k, v in item.items()}
    return item


def default_forward_loss(
    model: nn.Module,
    batch: tuple[torch.Tensor, ...],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Passe avant standard pour les lots de forme ``(inputs, targets)``."""
    inputs, targets = _move_to_device(batch, device)
    assert_same_device(model, inputs, targets)
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    return loss, outputs, targets


def default_batch_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    """Calcule le nombre de prédictions correctes pour des logits multi-classes."""
    preds = outputs.argmax(dim=-1)
    correct = int((preds == targets).sum().item())
    total = int(targets.numel())
    return correct, total


@dataclass
class TrainResult:
    """Résultat complet d'une session d'entraînement."""

    history: list[dict[str, Any]]
    summary: dict[str, Any]
    best_checkpoint_path: Path
    metrics_csv_path: Path
    config_path: Path
    summary_path: Path
    step_grad_norms: list[dict[str, float]] = field(default_factory=list)


StepFn = Callable[
    [nn.Module, Any, nn.Module, torch.device],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]
MetricAggFn = Callable[[torch.Tensor, torch.Tensor], tuple[int, int]]


class Trainer:
    """Boucle d'entraînement réutilisable pour les parties MLP, CNN et RNN/Seq2Seq."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        run_dirs: RunDirs,
        config: dict[str, Any] | None = None,
        step_fn: StepFn | None = None,
        accuracy_fn: MetricAggFn | None = default_batch_accuracy,
        max_grad_norm: float | None = None,
        early_stopping_patience: int | None = None,
        monitor: str = "val_loss",
        mode: str = "min",
        log_step_grads: bool = False,
        seed: int = 42,
        smoke: bool = False,
    ) -> None:
        """Initialise l'entraîneur générique.

        Args:
            model: Modèle PyTorch déjà initialisé (et passé à vide si couches Lazy).
            optimizer: Optimiseur PyTorch.
            criterion: Fonction de perte.
            device: Périphérique cible (CPU ou CUDA).
            run_dirs: Dossiers de sortie (isolés si ``smoke=True``).
            config: Dictionnaire de configuration à sauvegarder.
            step_fn: Fonction personnalisée ``(model, batch, criterion, device) -> (loss, outputs, targets)``.
            accuracy_fn: Fonction optionnelle ``(outputs, targets) -> (correct, total)``.
            max_grad_norm: Seuil maximal de la norme L2 du gradient (clipping).
            early_stopping_patience: Nombre d'époques sans amélioration avant arrêt anticipé.
            monitor: Nom de la métrique suivie pour sélectionner le meilleur checkpoint.
            mode: ``"min"`` ou ``"max"`` selon le sens d'optimisation de ``monitor``.
            log_step_grads: Si True, enregistre la norme du gradient à chaque mini-lot.
            seed: Graine aléatoire consignée dans le résumé.
            smoke: Indique si l'exécution est un test rapide (``--smoke``).
        """
        if mode not in {"min", "max"}:
            raise ValueError(f"mode doit être 'min' ou 'max', reçu : {mode!r}.")
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.run_dirs = run_dirs
        self.config = dict(config) if config is not None else {}
        self.step_fn = step_fn if step_fn is not None else default_forward_loss
        self.accuracy_fn = accuracy_fn
        self.max_grad_norm = max_grad_norm
        self.early_stopping_patience = early_stopping_patience
        self.monitor = monitor
        self.mode = mode
        self.log_step_grads = log_step_grads
        self.seed = seed
        self.smoke = smoke

    def _is_better(self, current: float, best: float | None) -> bool:
        if best is None:
            return True
        if self.mode == "min":
            return current < best
        return current > best

    def _run_epoch(
        self,
        loader: Iterable[Any],
        training: bool,
        epoch: int,
        global_step: int,
        step_grad_norms: list[dict[str, float]],
    ) -> tuple[float, float | None, float, float, int]:
        self.model.train(training)
        loss_sum = 0.0
        sample_count = 0
        correct_sum = 0
        total_sum = 0
        grad_before_list: list[float] = []
        grad_after_list: list[float] = []

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in loader:
                if training:
                    self.optimizer.zero_grad()

                loss, outputs, targets = self.step_fn(
                    self.model, batch, self.criterion, self.device
                )

                # Pondération par le nombre d'éléments du lot (ou 1 si perte scalaire)
                batch_weight = int(targets.shape[0]) if hasattr(targets, "shape") and targets.ndim > 0 else 1
                loss_sum += float(loss.detach().item()) * batch_weight
                sample_count += batch_weight

                if self.accuracy_fn is not None:
                    correct, total = self.accuracy_fn(outputs.detach(), targets.detach())
                    correct_sum += correct
                    total_sum += total

                if training:
                    loss.backward()
                    norm_before = _compute_total_grad_norm(self.model.parameters())
                    if self.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=self.max_grad_norm
                        )
                        norm_after = _compute_total_grad_norm(self.model.parameters())
                    else:
                        norm_after = norm_before

                    grad_before_list.append(norm_before)
                    grad_after_list.append(norm_after)
                    global_step += 1
                    if self.log_step_grads:
                        step_grad_norms.append(
                            {
                                "epoch": float(epoch),
                                "step": float(global_step),
                                "loss": float(loss.detach().item()),
                                "grad_norm_before_clip": norm_before,
                                "grad_norm_after_clip": norm_after,
                            }
                        )
                    self.optimizer.step()

        avg_loss = loss_sum / max(sample_count, 1)
        avg_acc = (correct_sum / total_sum) if (self.accuracy_fn is not None and total_sum > 0) else None
        mean_grad_before = sum(grad_before_list) / len(grad_before_list) if grad_before_list else 0.0
        max_grad_before = max(grad_before_list) if grad_before_list else 0.0
        return avg_loss, avg_acc, mean_grad_before, max_grad_before, global_step

    def fit(
        self,
        train_loader: Iterable[Any],
        val_loader: Iterable[Any] | None = None,
        epochs: int = 10,
        checkpoint_name: str = "best_model.pt",
        restore_best: bool = True,
    ) -> TrainResult:
        """Exécute l'entraînement, journalise les métriques et sauvegarde le meilleur modèle."""
        self.run_dirs.create()
        config_path = save_config(self.config, self.run_dirs.logs / "config.yaml")
        best_ckpt_path = self.run_dirs.checkpoints / checkpoint_name

        history: list[dict[str, Any]] = []
        step_grad_norms: list[dict[str, float]] = []
        best_score: float | None = None
        best_epoch = 0
        no_improve_epochs = 0
        global_step = 0

        start_time = time.perf_counter()

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            train_loss, train_acc, grad_mean, grad_max, global_step = self._run_epoch(
                train_loader,
                training=True,
                epoch=epoch,
                global_step=global_step,
                step_grad_norms=step_grad_norms,
            )

            row: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "grad_norm_mean": grad_mean,
                "grad_norm_max": grad_max,
            }
            if train_acc is not None:
                row["train_acc"] = train_acc

            if val_loader is not None:
                val_loss, val_acc, _, _, _ = self._run_epoch(
                    val_loader,
                    training=False,
                    epoch=epoch,
                    global_step=global_step,
                    step_grad_norms=step_grad_norms,
                )
                row["val_loss"] = val_loss
                if val_acc is not None:
                    row["val_acc"] = val_acc

            row["epoch_time_sec"] = round(time.perf_counter() - t0, 4)
            history.append(row)

            # Détermination de la métrique surveillée
            monitor_key = self.monitor if self.monitor in row else "train_loss"
            current_score = float(row[monitor_key])
            if self._is_better(current_score, best_score):
                best_score = current_score
                best_epoch = epoch
                no_improve_epochs = 0
                save_checkpoint(self.model, best_ckpt_path)
            else:
                no_improve_epochs += 1

            if (
                self.early_stopping_patience is not None
                and no_improve_epochs >= self.early_stopping_patience
            ):
                break

        total_time = round(time.perf_counter() - start_time, 4)

        if restore_best and best_ckpt_path.exists():
            load_checkpoint(self.model, best_ckpt_path, device=self.device)

        metrics_csv_path = save_metrics_csv(history, self.run_dirs.logs / "metrics.csv")
        if self.log_step_grads and step_grad_norms:
            save_metrics_csv(step_grad_norms, self.run_dirs.logs / "step_grad_norms.csv")

        summary: dict[str, Any] = {
            "seed": self.seed,
            "smoke": self.smoke,
            "epochs_completed": len(history),
            "epochs_requested": epochs,
            "best_epoch": best_epoch,
            "monitor": self.monitor,
            "mode": self.mode,
            "best_score": best_score,
            "training_time_sec": total_time,
            "num_parameters_trainable": count_parameters(self.model, trainable_only=True),
            "num_parameters_total": count_parameters(self.model, trainable_only=False),
            "max_grad_norm": self.max_grad_norm,
            "early_stopping_patience": self.early_stopping_patience,
            "device_info": device_info(self.device),
        }
        summary_path = save_json(summary, self.run_dirs.logs / "summary.json")

        return TrainResult(
            history=history,
            summary=summary,
            best_checkpoint_path=best_ckpt_path,
            metrics_csv_path=metrics_csv_path,
            config_path=config_path,
            summary_path=summary_path,
            step_grad_norms=step_grad_norms,
        )
