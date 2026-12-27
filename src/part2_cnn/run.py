"""Exécution expérimentale de la Partie II — CNN / LeNet sur Fashion-MNIST.

Couvre :
- vérification des calculs manuels (corrélation croisée, pooling, dimensions) face à PyTorch ;
- inspection des dimensions intermédiaires de LeNet ;
- entraînement de LeNet baseline (Sigmoid + AvgPool), variante améliorée (ReLU + MaxPool),
  5 ablations facteur par facteur et MLP de comparaison sur le même découpage ;
- visualisation des cartes de caractéristiques et matrices de confusion ;
- évaluation finale sur le jeu de test du modèle retenu sur validation.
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
from src.common.plots import plot_confusion_matrix
from src.part2_cnn.data import FashionDataBundle, prepare_fashion_mnist
from src.part2_cnn.models import (
    LeNet,
    build_part2_model,
    extract_conv_feature_maps,
    init_lazy_and_weights,
    trace_layer_shapes,
)
from src.part2_cnn.ops import verify_manual_ops_against_pytorch


def _predict_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Prédit les classes et renvoie ``(preds, targets)`` sur un DataLoader."""
    model.eval()
    preds_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            assert_same_device(model, x_batch, y_batch)
            logits = model(x_batch)
            preds_list.append(logits.argmax(dim=-1).cpu().numpy())
            targets_list.append(y_batch.cpu().numpy())
    return np.concatenate(preds_list, axis=0), np.concatenate(targets_list, axis=0)


def _plot_sample_images(bundle: FashionDataBundle, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(10, len(bundle.sample_images))
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.5))
    for i, ax in enumerate(axes.flat):
        if i < n:
            img = bundle.sample_images[i, 0].numpy() * bundle.train_std + bundle.train_mean
            ax.imshow(img, cmap="gray")
            lbl = int(bundle.sample_labels[i].item())
            ax.set_title(bundle.class_names[lbl], fontsize=9)
        ax.axis("off")
    fig.suptitle("Exemples du jeu Fashion-MNIST (une image par classe)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_edge_detection_demo(worked: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_img = np.asarray(worked["edge_input"], dtype=float)
    y_out = np.asarray(worked["edge_output"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    im0 = axes[0].imshow(x_img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Entrée synthétique (6x8)")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)
    im1 = axes[1].imshow(y_out, cmap="bwr", vmin=-1, vmax=1)
    axes[1].set_title("Sortie après K = [[1, -1]] (6x7)")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_feature_maps(
    model: nn.Module,
    bundle: FashionDataBundle,
    device: torch.device,
    output_path: Path,
    selected_classes: tuple[int, ...] = (0, 7, 8),
) -> Path:
    """Visualise l'image d'entrée et les cartes de caractéristiques de Conv1 et Conv2."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chosen_idx = []
    for cls in selected_classes:
        matches = (bundle.sample_labels == cls).nonzero(as_tuple=False)
        if len(matches) > 0:
            chosen_idx.append(int(matches[0].item()))
    if not chosen_idx:
        chosen_idx = list(range(min(3, len(bundle.sample_images))))

    imgs = bundle.sample_images[chosen_idx]
    lbls = bundle.sample_labels[chosen_idx]
    fmaps = extract_conv_feature_maps(model, imgs, device)

    # 1 image d'entrée + 6 cartes Conv1 + 6 premières cartes Conv2
    n_conv1_show = min(6, fmaps[0][1].shape[1]) if len(fmaps) >= 1 else 0
    n_conv2_show = min(6, fmaps[1][1].shape[1]) if len(fmaps) >= 2 else 0
    ncols = 1 + n_conv1_show + n_conv2_show
    nrows = len(chosen_idx)

    fig, axes = plt.subplots(nrows, ncols, figsize=(1.55 * ncols, 2.0 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r in range(nrows):
        orig = imgs[r, 0].numpy() * bundle.train_std + bundle.train_mean
        axes[r, 0].imshow(orig, cmap="gray")
        axes[r, 0].set_title(bundle.class_names[int(lbls[r].item())], fontsize=8)
        axes[r, 0].axis("off")

        col = 1
        for k in range(n_conv1_show):
            axes[r, col].imshow(fmaps[0][1][r, k].numpy(), cmap="viridis")
            if r == 0:
                axes[r, col].set_title(f"C1-{k}", fontsize=7)
            axes[r, col].axis("off")
            col += 1
        for k in range(n_conv2_show):
            axes[r, col].imshow(fmaps[1][1][r, k].numpy(), cmap="magma")
            if r == 0:
                axes[r, col].set_title(f"C2-{k}", fontsize=7)
            axes[r, col].axis("off")
            col += 1

    fig.suptitle("Cartes de caractéristiques internes (Conv1 en viridis, Conv2 en magma)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_ablation_bar(ablation_rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["factor"] for r in ablation_rows]
    accs = [r["val_acc"] for r in ablation_rows]
    params = [r["num_parameters"] / 1000.0 for r in ablation_rows]
    times = [r["training_time_sec"] for r in ablation_rows]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].barh(x, accs, color="steelblue")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlim(max(0.0, min(accs) - 0.05), min(1.0, max(accs) + 0.03))
    axes[0].set_xlabel("Exactitude de validation")
    axes[0].set_title("Exactitude (validation)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(x, params, color="darkorange")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels([""] * len(labels))
    axes[1].set_xlabel("Paramètres (milliers)")
    axes[1].set_title("Taille du modèle")
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(x, times, color="seagreen")
    axes[2].set_yticks(x)
    axes[2].set_yticklabels([""] * len(labels))
    axes[2].set_xlabel("Temps d'entraînement (s)")
    axes[2].set_title("Coût temporel")
    axes[2].grid(axis="x", alpha=0.3)

    fig.suptitle("Étude d'ablation (un facteur modifié à la fois)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_model_curves(
    histories: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, hist in histories.items():
        ep = [r["epoch"] for r in hist]
        axes[0].plot(ep, [r["val_loss"] for r in hist], marker="o", markersize=3, label=label)
        axes[1].plot(ep, [r["val_acc"] for r in hist], marker="o", markersize=3, label=label)

    axes[0].set_title("Perte de validation (Fashion-MNIST)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte (CrossEntropy)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Exactitude de validation (Fashion-MNIST)")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Exactitude")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _train_single(
    cfg: dict[str, Any],
    bundle: FashionDataBundle,
    smoke: bool = False,
) -> tuple[nn.Module, TrainResult, dict[str, Any]]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    exp_name = cfg["experiment_name"]
    run_dirs = resolve_run_dirs("outputs", exp_name, smoke=smoke)

    model = build_part2_model(cfg["model"])
    t_cfg = cfg["training"]
    epochs = 1 if smoke else int(t_cfg.get("epochs", 15))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(t_cfg.get("learning_rate", 1e-3)),
    )
    criterion = nn.CrossEntropyLoss()

    run_config = dict(cfg)
    run_config["smoke"] = smoke
    run_config["resolved_epochs"] = epochs
    run_config["train_mean"] = bundle.train_mean
    run_config["train_std"] = bundle.train_std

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

    val_preds, val_true = _predict_loader(model, bundle.val_loader, device)
    val_metrics = classification_metrics(
        val_true, val_preds, average="macro", num_classes=10
    )

    extra = {
        "experiment_name": exp_name,
        "role": cfg.get("role", "cnn"),
        "ablation_factor": cfg.get("ablation_factor", exp_name),
        "val_metrics": val_metrics,
        "best_val_loss": float(result.summary["best_score"]),
    }
    save_json(extra, run_dirs.logs / "val_eval.json")
    return model, result, extra


def run_compare(config_paths: list[Path], smoke: bool = False) -> None:
    summary_dirs = resolve_run_dirs("outputs", "part2_cnn", smoke=smoke)
    first_cfg = load_config(config_paths[0])
    seed = int(first_cfg.get("seed", 42))
    d_cfg = first_cfg["data"]

    # 1. Vérification des opérations manuelles et calculs dimensionnels
    worked, ops_rows = verify_manual_ops_against_pytorch(seed=seed)
    save_json(worked, summary_dirs.logs / "worked_examples.json")
    save_metrics_csv(ops_rows, summary_dirs.tables / "manual_ops_verification.csv")
    save_metrics_csv(worked["dimension_checks"], summary_dirs.tables / "dimension_checks.csv")
    _plot_edge_detection_demo(worked, summary_dirs.figures / "edge_detection_demo.png")

    # 2. Trace des dimensions intermédiaires de LeNet
    lenet_probe = init_lazy_and_weights(LeNet(num_classes=10))
    lenet_shapes = trace_layer_shapes(lenet_probe, (1, 1, 28, 28))
    save_metrics_csv(lenet_shapes, summary_dirs.tables / "lenet_shapes.csv")

    # 3. Chargement de Fashion-MNIST (50k train / 10k val / 10k test)
    bundle = prepare_fashion_mnist(
        data_dir=d_cfg.get("data_dir", "data/fashion_mnist"),
        val_size=int(d_cfg.get("val_size", 10_000)),
        batch_size=int(d_cfg.get("batch_size", 128)),
        seed=seed,
        smoke=smoke,
        download=False,
    )
    save_json(bundle.stats, summary_dirs.logs / "dataset_stats.json")
    _plot_sample_images(bundle, summary_dirs.figures / "sample_images.png")

    # 4. Entraînement de tous les modèles sur le même découpage
    trained: dict[str, tuple[nn.Module, TrainResult, dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    key_histories: dict[str, list[dict[str, Any]]] = {}

    for cfg_path in config_paths:
        cfg = load_config(cfg_path)
        model, result, extra = _train_single(cfg, bundle, smoke=smoke)
        name = cfg["experiment_name"]
        trained[name] = (model, result, extra)

        row = {
            "experiment": name,
            "role": extra["role"],
            "factor": extra["ablation_factor"],
            "best_epoch": result.summary["best_epoch"],
            "epochs_completed": result.summary["epochs_completed"],
            "best_val_loss": round(extra["best_val_loss"], 6),
            "val_acc": round(extra["val_metrics"]["accuracy"], 6),
            "val_f1_macro": round(extra["val_metrics"]["f1"], 6),
            "num_parameters": result.summary["num_parameters_trainable"],
            "training_time_sec": result.summary["training_time_sec"],
        }
        all_rows.append(row)
        if extra["role"] in {"improved_reference", "ablation"}:
            ablation_rows.append(row)

        if name == "part2_lenet_baseline":
            key_histories["LeNet (Sigmoid + AvgPool)"] = result.history
        elif name == "part2_cnn_ref":
            key_histories["LeNet amélioré (ReLU + MaxPool)"] = result.history
        elif name == "part2_mlp_fashion":
            key_histories["MLP (784-256-128-10)"] = result.history

    save_metrics_csv(all_rows, summary_dirs.tables / "all_models_validation.csv")
    save_metrics_csv(ablation_rows, summary_dirs.tables / "ablation_study.csv")

    if ablation_rows:
        _plot_ablation_bar(ablation_rows, summary_dirs.figures / "ablation_comparison.png")
    if key_histories:
        _plot_model_curves(key_histories, summary_dirs.figures / "lenet_vs_improved_vs_mlp.png")

    # 5. Sélection du meilleur CNN sur la validation
    cnn_candidates = [
        (name, val) for name, val in trained.items() if val[2]["role"] != "mlp_comparison"
    ]
    best_name, (best_model, best_result, best_extra) = max(
        cnn_candidates, key=lambda item: float(item[1][2]["val_metrics"]["accuracy"])
    )

    device = get_device(first_cfg.get("device", "auto"))

    # Visualisation des cartes de caractéristiques sur le meilleur CNN
    _plot_feature_maps(
        best_model,
        bundle,
        device,
        summary_dirs.figures / "feature_maps_conv1_conv2.png",
    )

    # 6. Évaluation finale UNIQUE sur le jeu de test (meilleur CNN, LeNet baseline, référence et MLP)
    final_test_rows: list[dict[str, Any]] = []
    eval_names = []
    for cand in ("part2_lenet_baseline", "part2_cnn_ref", best_name, "part2_mlp_fashion"):
        if cand in trained and cand not in eval_names:
            eval_names.append(cand)

    best_test_metrics: dict[str, Any] = {}
    for name in eval_names:
        model, result, extra = trained[name]
        # Rechargement explicite du meilleur checkpoint avant évaluation test
        load_checkpoint(model, result.best_checkpoint_path, device=device)
        t_preds, t_true = _predict_loader(model, bundle.test_loader, device)
        tm = classification_metrics(t_true, t_preds, average="macro", num_classes=10)
        if name == best_name:
            best_test_metrics = tm
        final_test_rows.append(
            {
                "experiment": name,
                "val_acc": round(extra["val_metrics"]["accuracy"], 6),
                "test_acc": round(tm["accuracy"], 6),
                "test_precision_macro": round(tm["precision"], 6),
                "test_recall_macro": round(tm["recall"], 6),
                "test_f1_macro": round(tm["f1"], 6),
                "num_parameters": result.summary["num_parameters_trainable"],
                "training_time_sec": result.summary["training_time_sec"],
            }
        )

    save_metrics_csv(final_test_rows, summary_dirs.tables / "final_test_comparison.csv")
    plot_confusion_matrix(
        best_test_metrics["confusion_matrix"],
        bundle.class_names,
        summary_dirs.figures / "best_cnn_confusion_matrix_test.png",
        title=f"Matrice de confusion — Test ({best_name})",
    )

    final_summary = {
        "smoke": smoke,
        "selected_model": best_name,
        "selection_criterion": "val_acc (maximisation sur validation)",
        "val_metrics": best_extra["val_metrics"],
        "test_metrics": best_test_metrics,
        "final_test_comparison": final_test_rows,
        "ablation_study": ablation_rows,
        "device_info": best_result.summary["device_info"],
        "best_checkpoint_path": str(best_result.best_checkpoint_path),
    }
    save_json(final_summary, summary_dirs.logs / "part2_summary.json")

    print("=== Partie II terminée ===")
    print(f"Meilleur CNN (validation) : {best_name}")
    print(f"Validation : acc={best_extra['val_metrics']['accuracy']:.4f}, F1_macro={best_extra['val_metrics']['f1']:.4f}")
    print(f"Test       : acc={best_test_metrics['accuracy']:.4f}, F1_macro={best_test_metrics['f1']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exécution de la Partie II (CNN Fashion-MNIST).")
    parser.add_argument("--config", type=Path, default=None, help="Fichier YAML unique.")
    parser.add_argument("--compare", action="store_true", help="Lance toute la campagne comparative.")
    parser.add_argument("--smoke", action="store_true", help="Mode rapide (sous-ensemble, 1 époque).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_configs = [
        Path("configs/part2_lenet_baseline.yaml"),
        Path("configs/part2_cnn_ref.yaml"),
        Path("configs/part2_ablation_no_padding.yaml"),
        Path("configs/part2_ablation_stride2.yaml"),
        Path("configs/part2_ablation_avgpool.yaml"),
        Path("configs/part2_ablation_more_filters.yaml"),
        Path("configs/part2_ablation_1x1_conv.yaml"),
        Path("configs/part2_mlp_fashion.yaml"),
    ]
    if args.compare or args.config is None:
        run_compare(default_configs, smoke=args.smoke)
    else:
        cfg = load_config(args.config)
        d_cfg = cfg["data"]
        bundle = prepare_fashion_mnist(
            data_dir=d_cfg.get("data_dir", "data/fashion_mnist"),
            val_size=int(d_cfg.get("val_size", 10_000)),
            batch_size=int(d_cfg.get("batch_size", 128)),
            seed=int(cfg.get("seed", 42)),
            smoke=args.smoke,
            download=False,
        )
        _, result, extra = _train_single(cfg, bundle, smoke=args.smoke)
        print(
            f"Run {cfg['experiment_name']} terminé — "
            f"val_acc={extra['val_metrics']['accuracy']:.4f}, "
            f"params={result.summary['num_parameters_trainable']}, "
            f"time={result.summary['training_time_sec']}s"
        )


if __name__ == "__main__":
    main()
