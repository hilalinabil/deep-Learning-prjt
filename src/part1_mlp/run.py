"""Exécution expérimentale de la Partie I — MLP sur Adult Income.

Permet soit de lancer une expérience YAML unique (``--config``), soit de lancer
la suite comparative complète (``--compare``) comprenant :
- inspection de ``named_parameters()`` et ``state_dict()`` ;
- vérification d'équivalence entre ``nn.Sequential`` et classe ``MLP`` ;
- comparaison des initialisations gaussienne, constante et Xavier ;
- diagnostic de symétrie sous initialisation constante (sans dropout) ;
- baselines classe majoritaire et régression logistique ;
- vérification device modèle/données et preuve de rechargement identique ;
- évaluation finale unique sur le jeu de test du modèle choisi sur validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn

from src.common import (
    Trainer,
    TrainResult,
    assert_same_device,
    classification_metrics,
    get_device,
    load_checkpoint,
    load_config,
    resolve_run_dirs,
    save_json,
    save_metrics_csv,
    set_seed,
)
from src.common.plots import plot_confusion_matrix, plot_learning_curves
from src.part1_mlp.data import AdultDataBundle, prepare_adult_data
from src.part1_mlp.models import (
    apply_initialization,
    build_mlp,
    copy_linear_weights,
    diagnose_symmetry,
    inspect_model_parameters,
)

CLASS_NAMES = ["<=50K", ">50K"]


def _predict_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule les logits, prédictions et étiquettes vraies sur un DataLoader."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            assert_same_device(model, x_batch, y_batch)
            logits = model(x_batch)
            preds = logits.argmax(dim=-1)
            all_logits.append(logits.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_targets, axis=0),
    )


def _plot_init_comparison(
    histories: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> Path:
    """Trace côte à côte la perte et l'exactitude de validation par initialisation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = {
        "normal": "Gaussienne (std=0.01)",
        "constant": "Constante (1.0)",
        "xavier": "Xavier uniforme",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, hist in histories.items():
        epochs = [r["epoch"] for r in hist]
        lbl = labels.get(name, name)
        axes[0].plot(epochs, [r["val_loss"] for r in hist], marker="o", markersize=3, label=lbl)
        axes[1].plot(epochs, [r["val_acc"] for r in hist], marker="o", markersize=3, label=lbl)

    axes[0].set_title("Perte de validation selon l'initialisation")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte (CrossEntropy)")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Exactitude de validation selon l'initialisation")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Exactitude")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_model_comparison(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Compare graphiquement les baselines et le meilleur MLP sur validation et test."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["model"] for r in rows]
    val_acc = [r["val_acc"] for r in rows]
    test_acc = [r["test_acc"] for r in rows]
    val_f1 = [r["val_f1"] for r in rows]
    test_f1 = [r["test_f1"] for r in rows]

    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 1.5 * width, val_acc, width, label="Exactitude (val)")
    ax.bar(x - 0.5 * width, test_acc, width, label="Exactitude (test)")
    ax.bar(x + 0.5 * width, val_f1, width, label="F1-score (val)")
    ax.bar(x + 1.5 * width, test_f1, width, label="F1-score (test)")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des baselines et du meilleur MLP (Adult Income)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _verify_reload_identical(
    model_builder: Any,
    trained_model: nn.Module,
    ckpt_path: Path,
    probe_x: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Recharge le state_dict dans un nouveau modèle et prouve l'identité des sorties."""
    trained_model.eval()
    probe_dev = probe_x.to(device)
    assert_same_device(trained_model, probe_dev)
    with torch.no_grad():
        ref_logits = trained_model(probe_dev)
        ref_preds = ref_logits.argmax(dim=-1)

    reloaded = model_builder()
    load_checkpoint(reloaded, ckpt_path, device=device)
    assert_same_device(reloaded, probe_dev)
    with torch.no_grad():
        new_logits = reloaded(probe_dev)
        new_preds = new_logits.argmax(dim=-1)

    max_abs_diff = float((ref_logits - new_logits).abs().max().item())
    return {
        "checkpoint_path": str(ckpt_path),
        "probe_size": int(probe_x.shape[0]),
        "logits_bitwise_equal": bool(torch.equal(ref_logits, new_logits)),
        "preds_equal": bool(torch.equal(ref_preds, new_preds)),
        "max_abs_logit_diff": max_abs_diff,
        "model_device": str(next(reloaded.parameters()).device),
        "input_device": str(probe_dev.device),
        "output_device": str(new_logits.device),
    }


def _train_single(
    cfg: dict[str, Any],
    bundle: AdultDataBundle,
    smoke: bool = False,
) -> tuple[nn.Module, TrainResult, dict[str, Any]]:
    """Entraîne un MLP à partir d'une configuration YAML et d'un bundle déjà préparé."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = get_device(cfg.get("device", "auto"))
    exp_name = cfg.get("experiment_name", "part1_mlp")
    run_dirs = resolve_run_dirs("outputs", exp_name, smoke=smoke)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    hidden_dims = tuple(int(h) for h in m_cfg.get("hidden_dims", [128, 64]))
    dropout = float(m_cfg.get("dropout", 0.2))
    num_classes = int(m_cfg.get("num_classes", 2))
    init_strategy = m_cfg.get("init_strategy", "xavier")
    normal_std = float(m_cfg.get("normal_std", 0.01))
    constant_value = float(m_cfg.get("constant_value", 1.0))

    def _make_model() -> nn.Module:
        return build_mlp(
            architecture=m_cfg.get("architecture", "custom"),
            input_dim=bundle.input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            num_classes=num_classes,
        )

    model = _make_model()
    apply_initialization(
        model,
        strategy=init_strategy,
        normal_std=normal_std,
        constant_value=constant_value,
    )
    model.to(device)

    epochs = 1 if smoke else int(t_cfg.get("epochs", 30))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(t_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(t_cfg.get("weight_decay", 0.0)),
    )
    criterion = nn.CrossEntropyLoss()

    run_config = dict(cfg)
    run_config["smoke"] = smoke
    run_config["input_dim"] = bundle.input_dim
    run_config["resolved_epochs"] = epochs

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dirs=run_dirs,
        config=run_config,
        max_grad_norm=t_cfg.get("max_grad_norm"),
        early_stopping_patience=None if smoke else t_cfg.get("early_stopping_patience"),
        monitor=t_cfg.get("monitor", "val_loss"),
        mode=t_cfg.get("mode", "min"),
        seed=seed,
        smoke=smoke,
    )
    result = trainer.fit(bundle.train_loader, bundle.val_loader, epochs=epochs)

    # Vérification de la cohérence device et du rechargement identique
    probe_x = torch.from_numpy(bundle.X_val[: min(64, len(bundle.X_val))])
    reload_check = _verify_reload_identical(
        _make_model, model, result.best_checkpoint_path, probe_x, device
    )

    _, val_preds, val_true = _predict_loader(model, bundle.val_loader, device)
    val_metrics = classification_metrics(val_true, val_preds, average="binary", pos_label=1)

    extra = {
        "experiment_name": exp_name,
        "architecture": m_cfg.get("architecture", "custom"),
        "init_strategy": init_strategy,
        "val_metrics": val_metrics,
        "reload_check": reload_check,
        "best_val_loss": result.summary["best_score"],
    }
    save_json(extra, run_dirs.logs / "val_eval.json")
    return model, result, extra


def _run_baselines(
    bundle: AdultDataBundle,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Entraîne et évalue les baselines majoritaire et régression logistique."""
    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(bundle.X_train, bundle.y_train)
    maj_val = classification_metrics(bundle.y_val, majority.predict(bundle.X_val), average="binary")
    maj_test = classification_metrics(bundle.y_test, majority.predict(bundle.X_test), average="binary")

    logreg = LogisticRegression(max_iter=1000, random_state=seed)
    logreg.fit(bundle.X_train, bundle.y_train)
    lr_val = classification_metrics(bundle.y_val, logreg.predict(bundle.X_val), average="binary")
    lr_test = classification_metrics(bundle.y_test, logreg.predict(bundle.X_test), average="binary")

    return {
        "majority": {"val": maj_val, "test": maj_test, "num_parameters": 0},
        "logistic_regression": {
            "val": lr_val,
            "test": lr_test,
            "num_parameters": int(logreg.coef_.size + logreg.intercept_.size),
        },
    }


def _check_sequential_vs_custom(bundle: AdultDataBundle, seed: int = 42) -> dict[str, Any]:
    """Vérifie que nn.Sequential et la classe MLP donnent exactement la même sortie."""
    set_seed(seed)
    seq_model = build_mlp("sequential", input_dim=bundle.input_dim, hidden_dims=(128, 64), dropout=0.2)
    custom_model = build_mlp("custom", input_dim=bundle.input_dim, hidden_dims=(128, 64), dropout=0.2)
    copy_linear_weights(seq_model, custom_model)

    seq_model.eval()
    custom_model.eval()
    probe = torch.from_numpy(bundle.X_val[: min(64, len(bundle.X_val))])
    with torch.no_grad():
        out_seq = seq_model(probe)
        out_custom = custom_model(probe)

    return {
        "outputs_equal": bool(torch.equal(out_seq, out_custom)),
        "max_abs_diff": float((out_seq - out_custom).abs().max().item()),
        "seq_param_count": sum(p.numel() for p in seq_model.parameters()),
        "custom_param_count": sum(p.numel() for p in custom_model.parameters()),
        "seq_inspection": inspect_model_parameters(seq_model),
        "custom_inspection": inspect_model_parameters(custom_model),
    }


def run_compare(
    config_paths: list[Path],
    smoke: bool = False,
) -> None:
    """Exécute la campagne complète de la Partie I et génère tables et figures."""
    summary_dirs = resolve_run_dirs("outputs", "part1_mlp", smoke=smoke)

    first_cfg = load_config(config_paths[0])
    seed = int(first_cfg.get("seed", 42))
    d_cfg = first_cfg["data"]

    bundle = prepare_adult_data(
        batch_size=int(d_cfg.get("batch_size", 256)),
        train_ratio=float(d_cfg.get("train_ratio", 0.70)),
        val_ratio=float(d_cfg.get("val_ratio", 0.15)),
        test_ratio=float(d_cfg.get("test_ratio", 0.15)),
        seed=seed,
        data_home=d_cfg.get("data_home", "data/openml"),
        smoke=smoke,
        smoke_size=int(d_cfg.get("smoke_size", 600)),
    )
    save_json(bundle.stats, summary_dirs.logs / "dataset_stats.json")

    # 1. Inspection des paramètres et équivalence nn.Sequential vs MLP personnalisé
    equiv = _check_sequential_vs_custom(bundle, seed=seed)
    save_json(equiv, summary_dirs.logs / "param_inspection_and_equivalence.json")

    param_rows = equiv["custom_inspection"]["named_parameters"]
    save_metrics_csv(param_rows, summary_dirs.tables / "named_parameters_custom_mlp.csv")

    # 2. Diagnostic de symétrie (1 pas déterministe sans dropout)
    probe_x = torch.from_numpy(bundle.X_train[: min(128, len(bundle.X_train))])
    probe_y = torch.from_numpy(bundle.y_train[: min(128, len(bundle.y_train))])
    sym_rows = [
        diagnose_symmetry(bundle.input_dim, strat, probe_x, probe_y, hidden_dims=(128, 64))
        for strat in ("normal", "constant", "xavier")
    ]
    save_metrics_csv(sym_rows, summary_dirs.tables / "symmetry_diagnostic.csv")

    # 3. Comparaison des initialisations (et validation de nn.Sequential)
    init_rows: list[dict[str, Any]] = []
    init_histories: dict[str, list[dict[str, Any]]] = {}
    trained_models: dict[str, tuple[nn.Module, TrainResult, dict[str, Any]]] = {}

    for cfg_path in config_paths:
        cfg = load_config(cfg_path)
        model, result, extra = _train_single(cfg, bundle, smoke=smoke)
        key = cfg["experiment_name"]
        trained_models[key] = (model, result, extra)

        if extra["architecture"] == "custom":
            init_histories[extra["init_strategy"]] = result.history

        init_rows.append(
            {
                "experiment": key,
                "architecture": extra["architecture"],
                "init_strategy": extra["init_strategy"],
                "best_epoch": result.summary["best_epoch"],
                "epochs_completed": result.summary["epochs_completed"],
                "best_val_loss": round(float(extra["best_val_loss"]), 6),
                "val_acc": round(float(extra["val_metrics"]["accuracy"]), 6),
                "val_precision": round(float(extra["val_metrics"]["precision"]), 6),
                "val_recall": round(float(extra["val_metrics"]["recall"]), 6),
                "val_f1": round(float(extra["val_metrics"]["f1"]), 6),
                "num_parameters": result.summary["num_parameters_trainable"],
                "training_time_sec": result.summary["training_time_sec"],
                "reload_bitwise_equal": extra["reload_check"]["logits_bitwise_equal"],
                "max_abs_logit_diff": extra["reload_check"]["max_abs_logit_diff"],
            }
        )

    save_metrics_csv(init_rows, summary_dirs.tables / "init_and_arch_comparison.csv")
    if init_histories:
        _plot_init_comparison(init_histories, summary_dirs.figures / "init_comparison_curves.png")

    # 4. Sélection du meilleur modèle STRICTEMENT sur la validation (perte minimale)
    custom_candidates = [
        (key, trained_models[key])
        for key in trained_models
        if trained_models[key][2]["architecture"] == "custom"
    ]
    best_key, (best_model, best_result, best_extra) = min(
        custom_candidates,
        key=lambda item: float(item[1][2]["best_val_loss"]),
    )

    device = get_device(first_cfg.get("device", "auto"))
    _, test_preds, test_true = _predict_loader(best_model, bundle.test_loader, device)
    best_test_metrics = classification_metrics(test_true, test_preds, average="binary", pos_label=1)

    # 5. Baselines (majoritaire et régression logistique)
    baselines = _run_baselines(bundle, seed=seed)

    comparison_rows = [
        {
            "model": "Majoritaire",
            "val_acc": round(baselines["majority"]["val"]["accuracy"], 6),
            "val_precision": round(baselines["majority"]["val"]["precision"], 6),
            "val_recall": round(baselines["majority"]["val"]["recall"], 6),
            "val_f1": round(baselines["majority"]["val"]["f1"], 6),
            "test_acc": round(baselines["majority"]["test"]["accuracy"], 6),
            "test_precision": round(baselines["majority"]["test"]["precision"], 6),
            "test_recall": round(baselines["majority"]["test"]["recall"], 6),
            "test_f1": round(baselines["majority"]["test"]["f1"], 6),
            "num_parameters": 0,
        },
        {
            "model": "Rég. logistique",
            "val_acc": round(baselines["logistic_regression"]["val"]["accuracy"], 6),
            "val_precision": round(baselines["logistic_regression"]["val"]["precision"], 6),
            "val_recall": round(baselines["logistic_regression"]["val"]["recall"], 6),
            "val_f1": round(baselines["logistic_regression"]["val"]["f1"], 6),
            "test_acc": round(baselines["logistic_regression"]["test"]["accuracy"], 6),
            "test_precision": round(baselines["logistic_regression"]["test"]["precision"], 6),
            "test_recall": round(baselines["logistic_regression"]["test"]["recall"], 6),
            "test_f1": round(baselines["logistic_regression"]["test"]["f1"], 6),
            "num_parameters": baselines["logistic_regression"]["num_parameters"],
        },
        {
            "model": f"Meilleur MLP ({best_extra['init_strategy']})",
            "val_acc": round(best_extra["val_metrics"]["accuracy"], 6),
            "val_precision": round(best_extra["val_metrics"]["precision"], 6),
            "val_recall": round(best_extra["val_metrics"]["recall"], 6),
            "val_f1": round(best_extra["val_metrics"]["f1"], 6),
            "test_acc": round(best_test_metrics["accuracy"], 6),
            "test_precision": round(best_test_metrics["precision"], 6),
            "test_recall": round(best_test_metrics["recall"], 6),
            "test_f1": round(best_test_metrics["f1"], 6),
            "num_parameters": best_result.summary["num_parameters_trainable"],
        },
    ]
    save_metrics_csv(comparison_rows, summary_dirs.tables / "baselines_vs_best_mlp.csv")

    # Figures finales
    plot_learning_curves(
        best_result.history,
        summary_dirs.figures / "best_mlp_learning_curves.png",
        title=f"Meilleur MLP ({best_extra['init_strategy']})",
        metric_key="acc",
        metric_label="Exactitude",
    )
    plot_confusion_matrix(
        best_test_metrics["confusion_matrix"],
        CLASS_NAMES,
        summary_dirs.figures / "best_mlp_confusion_matrix_test.png",
        title=f"Matrice de confusion — Test ({best_extra['init_strategy']})",
    )
    _plot_model_comparison(
        comparison_rows,
        summary_dirs.figures / "baselines_vs_best_mlp.png",
    )

    final_summary = {
        "smoke": smoke,
        "selected_experiment": best_key,
        "selected_init": best_extra["init_strategy"],
        "selection_criterion": "val_loss (minimisation sur validation)",
        "val_metrics": best_extra["val_metrics"],
        "test_metrics": best_test_metrics,
        "baselines": baselines,
        "reload_check": best_extra["reload_check"],
        "sequential_vs_custom_outputs_equal": equiv["outputs_equal"],
        "sequential_vs_custom_max_abs_diff": equiv["max_abs_diff"],
        "device_info": best_result.summary["device_info"],
        "symmetry_diagnostic": sym_rows,
        "best_checkpoint_path": str(best_result.best_checkpoint_path),
        "training_time_sec": best_result.summary["training_time_sec"],
        "num_parameters": best_result.summary["num_parameters_trainable"],
    }
    save_json(final_summary, summary_dirs.logs / "part1_summary.json")

    print("=== Partie I terminée ===")
    print(f"Meilleur modèle (validation) : {best_key} (init={best_extra['init_strategy']})")
    print(
        f"Validation : acc={best_extra['val_metrics']['accuracy']:.4f}, "
        f"F1={best_extra['val_metrics']['f1']:.4f}"
    )
    print(
        f"Test       : acc={best_test_metrics['accuracy']:.4f}, "
        f"P={best_test_metrics['precision']:.4f}, "
        f"R={best_test_metrics['recall']:.4f}, "
        f"F1={best_test_metrics['f1']:.4f}"
    )
    print(f"Rechargement identique : {best_extra['reload_check']['logits_bitwise_equal']} "
          f"(diff max={best_extra['reload_check']['max_abs_logit_diff']})")
    print(f"Équivalence Sequential/MLP : {equiv['outputs_equal']} (diff max={equiv['max_abs_diff']})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exécution de la Partie I (MLP Adult Income).")
    parser.add_argument("--config", type=Path, default=None, help="Fichier YAML d'une expérience unique.")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Lance toutes les expériences comparatives de la Partie I.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Mode rapide (sous-ensemble réduit, 1 époque, sorties isolées dans outputs/smoke/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_configs = [
        Path("configs/part1_mlp_init_normal.yaml"),
        Path("configs/part1_mlp_init_constant.yaml"),
        Path("configs/part1_mlp_init_xavier.yaml"),
        Path("configs/part1_mlp_sequential.yaml"),
    ]
    if args.compare or args.config is None:
        run_compare(default_configs, smoke=args.smoke)
    else:
        cfg = load_config(args.config)
        d_cfg = cfg["data"]
        bundle = prepare_adult_data(
            batch_size=int(d_cfg.get("batch_size", 256)),
            train_ratio=float(d_cfg.get("train_ratio", 0.70)),
            val_ratio=float(d_cfg.get("val_ratio", 0.15)),
            test_ratio=float(d_cfg.get("test_ratio", 0.15)),
            seed=int(cfg.get("seed", 42)),
            data_home=d_cfg.get("data_home", "data/openml"),
            smoke=args.smoke,
            smoke_size=int(d_cfg.get("smoke_size", 600)),
        )
        _, result, extra = _train_single(cfg, bundle, smoke=args.smoke)
        print(
            f"Run {cfg['experiment_name']} terminé — "
            f"best_val_loss={extra['best_val_loss']:.4f}, "
            f"val_acc={extra['val_metrics']['accuracy']:.4f}, "
            f"time={result.summary['training_time_sec']}s"
        )


if __name__ == "__main__":
    main()
