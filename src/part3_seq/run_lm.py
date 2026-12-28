"""Exécution expérimentale de la Partie III — Modèles de langage (RNN, LSTM, GRU).

Couvre :
- référence bigramme avec lissage de Laplace (cf. §2.2 de la synthèse) ;
- entraînement contrôlé de RNN (sans/avec gradient clipping), LSTM, GRU et GRU profond ;
- journalisation fine des normes de gradient (effet du clipping / BPTT) ;
- évaluation en entropie croisée masquée et perplexité (PPL = exp(NLL)) ;
- génération de continuations sur amorces françaises ;
- sélection du meilleur modèle sur validation et évaluation finale sur test.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.common import (
    Trainer,
    TrainResult,
    assert_same_device,
    compute_perplexity,
    get_device,
    load_checkpoint,
    load_config,
    resolve_run_dirs,
    save_json,
    save_metrics_csv,
    set_seed,
)
from src.part3_seq.data import (
    TatoebaBundle,
    detokenize,
    masked_cross_entropy_loss,
    prepare_tatoeba_data,
    tokenize_fr,
)
from src.part3_seq.models import RecurrentLanguageModel, build_language_model
from src.part3_seq.vocab import Vocab


def lm_step_fn(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Passe avant standard pour un lot de modèle de langage ``(x, y, valid_len)``."""
    del criterion
    inputs, targets, valid_len = (t.to(device) for t in batch)
    assert_same_device(model, inputs, targets, valid_len)
    logits, _ = model(inputs)
    loss = masked_cross_entropy_loss(logits, targets, valid_len)
    return loss, logits, targets


@torch.no_grad()
def evaluate_lm_loss_ppl(
    model: RecurrentLanguageModel,
    loader: torch.utils.data.DataLoader[Any],
    device: torch.device,
) -> dict[str, float]:
    """Calcule la perte moyenne exacte pondérée par le nombre de tokens valides et la PPL."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    correct_tokens = 0

    for inputs, targets, valid_len in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        valid_len = valid_len.to(device)
        logits, _ = model(inputs)
        bsz, steps, vocab_size = logits.shape
        per_tok = F.cross_entropy(
            logits.reshape(bsz * steps, vocab_size),
            targets.reshape(bsz * steps),
            reduction="none",
        ).reshape(bsz, steps)
        mask = torch.arange(steps, device=device)[None, :] < valid_len[:, None]
        total_nll += float((per_tok * mask).sum().item())
        total_tokens += int(mask.sum().item())
        preds = logits.argmax(dim=-1)
        correct_tokens += int(((preds == targets) & mask).sum().item())

    avg_nll = total_nll / max(total_tokens, 1)
    return {
        "nll": float(avg_nll),
        "perplexity": compute_perplexity(avg_nll),
        "token_accuracy": float(correct_tokens / max(total_tokens, 1)),
        "num_tokens": float(total_tokens),
    }


def evaluate_bigram_baseline(
    train_pairs: list[tuple[list[str], list[str]]],
    eval_pairs: list[tuple[list[str], list[str]]],
    vocab: Vocab,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Évalue un modèle bigramme de Markov avec lissage additif (Laplace)."""
    unigram: Counter[int] = Counter()
    bigram: Counter[tuple[int, int]] = Counter()
    vocab_size = len(vocab)

    for fr_tok, _ in train_pairs:
        seq = [vocab.bos_idx] + vocab.to_indices(fr_tok) + [vocab.eos_idx]
        for prev_id, curr_id in zip(seq[:-1], seq[1:]):
            unigram[prev_id] += 1
            bigram[(prev_id, curr_id)] += 1

    total_nll = 0.0
    total_tokens = 0
    for fr_tok, _ in eval_pairs:
        seq = [vocab.bos_idx] + vocab.to_indices(fr_tok) + [vocab.eos_idx]
        for prev_id, curr_id in zip(seq[:-1], seq[1:]):
            num = bigram[(prev_id, curr_id)] + alpha
            den = unigram[prev_id] + alpha * vocab_size
            prob = num / den
            total_nll -= math.log(prob)
            total_tokens += 1

    avg_nll = total_nll / max(total_tokens, 1)
    return {
        "nll": float(avg_nll),
        "perplexity": compute_perplexity(avg_nll),
        "num_tokens": float(total_tokens),
    }


@torch.no_grad()
def generate_continuation(
    model: RecurrentLanguageModel,
    vocab: Vocab,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 12,
    temperature: float = 0.8,
) -> str:
    """Génère une suite en français à partir d'une amorce textuelle."""
    model.eval()
    prompt_tokens = tokenize_fr(prompt)
    ids = [vocab.bos_idx] + vocab.to_indices(prompt_tokens)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, state = model(x)

    generated: list[int] = []
    next_logits = logits[:, -1, :]
    for _ in range(max_new_tokens):
        # Éviter de générer <pad> ou <unk>
        next_logits[:, vocab.pad_idx] = -1e9
        next_logits[:, vocab.unk_idx] = -1e9
        if temperature <= 0.0:
            next_id = int(next_logits.argmax(dim=-1).item())
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        if next_id == vocab.eos_idx:
            break
        generated.append(next_id)
        step_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        step_logits, state = model(step_x, state)
        next_logits = step_logits[:, -1, :]

    full_tokens = prompt_tokens + vocab.to_tokens(generated, stop_at_eos=True, skip_special=True)
    return detokenize(full_tokens)


def run_single_lm(
    config: dict[str, Any],
    bundle: TatoebaBundle | None = None,
    smoke: bool = False,
    base_output_dir: str | Path = "outputs",
) -> tuple[RecurrentLanguageModel, TrainResult, dict[str, Any], TatoebaBundle]:
    """Exécute un entraînement complet d'un modèle de langage selon ``config``."""
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = get_device(str(config.get("device", "auto")))
    exp_name = str(config["experiment_name"])

    if bundle is None:
        data_cfg = config.get("data", {})
        bundle = prepare_tatoeba_data(
            data_path=data_cfg.get("data_path", "data/tatoeba/fra-eng/fra.txt"),
            min_tokens=int(data_cfg.get("min_tokens", 2)),
            max_tokens=int(data_cfg.get("max_tokens", 12)),
            max_pairs=data_cfg.get("max_pairs", 25000),
            val_ratio=float(data_cfg.get("val_ratio", 0.1)),
            test_ratio=float(data_cfg.get("test_ratio", 0.1)),
            min_freq=int(data_cfg.get("min_freq", 2)),
            batch_size=int(data_cfg.get("batch_size", 128)),
            seed=seed,
            smoke=smoke,
        )

    model_cfg = config["model"]
    train_cfg = config["training"]
    epochs = 2 if smoke else int(train_cfg.get("epochs", 20))
    lr = float(train_cfg.get("learning_rate", 0.002))
    max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
    max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else None
    patience = train_cfg.get("early_stopping_patience", 4)
    patience = int(patience) if patience is not None else None

    model = build_language_model(
        model_cfg,
        vocab_size=len(bundle.src_vocab),
        padding_idx=bundle.src_vocab.pad_idx,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    run_dirs = resolve_run_dirs(base_output_dir, exp_name, smoke=smoke)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dirs=run_dirs,
        config=config,
        step_fn=lm_step_fn,
        accuracy_fn=None,
        max_grad_norm=max_grad_norm,
        early_stopping_patience=patience,
        monitor=str(train_cfg.get("monitor", "val_loss")),
        mode=str(train_cfg.get("mode", "min")),
        log_step_grads=bool(train_cfg.get("log_step_grads", True)),
        seed=seed,
        smoke=smoke,
    )

    result = trainer.fit(
        train_loader=bundle.lm_train_loader,
        val_loader=bundle.lm_val_loader,
        epochs=epochs,
        restore_best=True,
    )

    val_eval = evaluate_lm_loss_ppl(model, bundle.lm_val_loader, device)
    val_eval["experiment"] = exp_name
    val_eval["cell_type"] = str(model_cfg["cell_type"])
    val_eval["num_layers"] = int(model_cfg.get("num_layers", 1))
    val_eval["max_grad_norm"] = max_grad_norm
    save_json(val_eval, run_dirs.logs / "val_eval.json")
    return model, result, val_eval, bundle


def _plot_lm_comparisons(
    histories: dict[str, list[dict[str, Any]]],
    step_grads: dict[str, list[dict[str, float]]],
    comparison_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Produit les figures de synthèse de la Partie III."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Courbes de perplexité de validation et de perte d'entraînement
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for name, hist in histories.items():
        epochs = [r["epoch"] for r in hist]
        val_ppls = [compute_perplexity(float(r["val_loss"])) for r in hist]
        tr_losses = [float(r["train_loss"]) for r in hist]
        label = name.replace("part3_lm_", "")
        axes[0].plot(epochs, tr_losses, marker="o", markersize=3, label=label)
        axes[1].plot(epochs, val_ppls, marker="o", markersize=3, label=label)
    axes[0].set_title("Perte d'entraînement (entropie croisée masquée)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Perplexité de validation")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Perplexité (plus bas = meilleur)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "lm_learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Effet du gradient clipping sur le RNN simple
    if "part3_lm_rnn_noclip" in step_grads and "part3_lm_rnn_clip" in step_grads:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
        sg_noclip = step_grads["part3_lm_rnn_noclip"]
        sg_clip = step_grads["part3_lm_rnn_clip"]
        axes[0].plot(
            [r["step"] for r in sg_noclip],
            [r["grad_norm_before_clip"] for r in sg_noclip],
            alpha=0.75,
            linewidth=0.9,
            label="Sans clipping",
        )
        axes[0].plot(
            [r["step"] for r in sg_clip],
            [r["grad_norm_after_clip"] for r in sg_clip],
            alpha=0.85,
            linewidth=0.9,
            label="Avec clipping (θ=1.0)",
        )
        axes[0].set_title("Norme L2 du gradient par pas (RNN simple)")
        axes[0].set_xlabel("Pas d'optimisation")
        axes[0].set_ylabel("Norme L2 du gradient")
        axes[0].set_yscale("log")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].plot(
            [r["step"] for r in sg_clip],
            [r["grad_norm_before_clip"] for r in sg_clip],
            alpha=0.55,
            linewidth=0.9,
            label="Avant clipping",
        )
        axes[1].plot(
            [r["step"] for r in sg_clip],
            [r["grad_norm_after_clip"] for r in sg_clip],
            alpha=0.9,
            linewidth=0.9,
            label="Après clipping (θ=1.0)",
        )
        axes[1].axhline(1.0, color="crimson", linestyle="--", linewidth=1.0, label="Seuil θ=1.0")
        axes[1].set_title("Écrêtage effectif lors de l'entraînement du RNN clippé")
        axes[1].set_xlabel("Pas d'optimisation")
        axes[1].set_ylabel("Norme L2 du gradient")
        axes[1].grid(alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "gradient_clipping_effect.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3. Comparaison finale (perplexité validation, paramètres, temps)
    labels = [r["model"].replace("part3_lm_", "") for r in comparison_rows]
    ppls = [r["val_perplexity"] for r in comparison_rows]
    times = [r["training_time_sec"] for r in comparison_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    colors = ["#7f8c8d" if lbl == "Bigramme (Laplace)" else "#2980b9" for lbl in labels]
    bars = axes[0].bar(labels, ppls, color=colors)
    axes[0].set_title("Perplexité sur validation")
    axes[0].set_ylabel("PPL (log)")
    axes[0].set_yscale("log")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, ppls):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.05,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    bars2 = axes[1].bar(labels, times, color="#16a085")
    axes[1].set_title("Temps total d'entraînement (s)")
    axes[1].set_ylabel("Secondes")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars2, times):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(times) * 0.02,
            f"{val:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "lm_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_all_part3(
    smoke: bool = False,
    base_output_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Lance toutes les expériences comparatives de la Partie III (LM)."""
    config_paths = [
        Path("configs/part3_lm_rnn_noclip.yaml"),
        Path("configs/part3_lm_rnn_clip.yaml"),
        Path("configs/part3_lm_lstm.yaml"),
        Path("configs/part3_lm_gru.yaml"),
        Path("configs/part3_lm_gru_2layer.yaml"),
    ]
    configs = [load_config(p) for p in config_paths]
    seed = int(configs[0].get("seed", 42))
    set_seed(seed)
    device = get_device(str(configs[0].get("device", "auto")))

    data_cfg = configs[0].get("data", {})
    bundle = prepare_tatoeba_data(
        data_path=data_cfg.get("data_path", "data/tatoeba/fra-eng/fra.txt"),
        min_tokens=int(data_cfg.get("min_tokens", 2)),
        max_tokens=int(data_cfg.get("max_tokens", 12)),
        max_pairs=data_cfg.get("max_pairs", 25000),
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        test_ratio=float(data_cfg.get("test_ratio", 0.1)),
        min_freq=int(data_cfg.get("min_freq", 2)),
        batch_size=int(data_cfg.get("batch_size", 128)),
        seed=seed,
        smoke=smoke,
    )

    agg_dirs = resolve_run_dirs(base_output_dir, "part3_lm", smoke=smoke)
    save_json(bundle.stats, agg_dirs.logs / "dataset_stats.json")

    # Référence n-gramme (bigramme lissé Laplace)
    bigram_val = evaluate_bigram_baseline(bundle.train_pairs, bundle.val_pairs, bundle.src_vocab, alpha=1.0)
    bigram_test = evaluate_bigram_baseline(bundle.train_pairs, bundle.test_pairs, bundle.src_vocab, alpha=1.0)

    comparison_rows: list[dict[str, Any]] = [
        {
            "model": "Bigramme (Laplace)",
            "cell_type": "ngram",
            "num_layers": 0,
            "max_grad_norm": "n/a",
            "best_epoch": 0,
            "epochs_completed": 0,
            "val_nll": round(bigram_val["nll"], 4),
            "val_perplexity": round(bigram_val["perplexity"], 2),
            "val_token_acc": 0.0,
            "test_nll": round(bigram_test["nll"], 4),
            "test_perplexity": round(bigram_test["perplexity"], 2),
            "test_token_acc": 0.0,
            "grad_norm_max_peak": 0.0,
            "num_parameters": 0,
            "training_time_sec": 0.0,
        }
    ]

    histories: dict[str, list[dict[str, Any]]] = {}
    step_grads: dict[str, list[dict[str, float]]] = {}
    results_map: dict[str, tuple[TrainResult, dict[str, Any], dict[str, Any]]] = {}

    for cfg in configs:
        name = str(cfg["experiment_name"])
        model, result, val_eval, _ = run_single_lm(
            cfg,
            bundle=bundle,
            smoke=smoke,
            base_output_dir=base_output_dir,
        )
        # Recharger le meilleur checkpoint et évaluer sur le test uniquement pour consignation finale
        load_checkpoint(model, result.best_checkpoint_path, device=device)
        test_eval = evaluate_lm_loss_ppl(model, bundle.lm_test_loader, device)

        peak_grad = max((float(r["grad_norm_max"]) for r in result.history), default=0.0)
        mean_grad = float(np.mean([float(r["grad_norm_mean"]) for r in result.history])) if result.history else 0.0

        histories[name] = result.history
        step_grads[name] = result.step_grad_norms
        results_map[name] = (result, val_eval, test_eval)

        comparison_rows.append(
            {
                "model": name,
                "cell_type": str(cfg["model"]["cell_type"]),
                "num_layers": int(cfg["model"].get("num_layers", 1)),
                "max_grad_norm": str(cfg["training"].get("max_grad_norm", "none")),
                "best_epoch": result.summary["best_epoch"],
                "epochs_completed": result.summary["epochs_completed"],
                "val_nll": round(val_eval["nll"], 4),
                "val_perplexity": round(val_eval["perplexity"], 2),
                "val_token_acc": round(val_eval["token_accuracy"], 4),
                "test_nll": round(test_eval["nll"], 4),
                "test_perplexity": round(test_eval["perplexity"], 2),
                "test_token_acc": round(test_eval["token_accuracy"], 4),
                "grad_norm_mean": round(mean_grad, 4),
                "grad_norm_max_peak": round(peak_grad, 4),
                "num_parameters": result.summary["num_parameters_total"],
                "training_time_sec": result.summary["training_time_sec"],
            }
        )

    # Sélection du meilleur modèle STRICTEMENT sur validation (perplexité minimale)
    neural_rows = [r for r in comparison_rows if r["cell_type"] != "ngram"]
    best_row = min(neural_rows, key=lambda r: r["val_perplexity"])
    best_name = str(best_row["model"])
    best_cfg = next(c for c in configs if c["experiment_name"] == best_name)
    best_result, best_val, best_test = results_map[best_name]

    # Génération qualitative avec le meilleur modèle
    best_model = build_language_model(
        best_cfg["model"],
        vocab_size=len(bundle.src_vocab),
        padding_idx=bundle.src_vocab.pad_idx,
    )
    load_checkpoint(best_model, best_result.best_checkpoint_path, device=device)

    prompts = ["je suis", "il fait", "nous avons", "c'est", "vous pouvez", "j'ai"]
    set_seed(seed)
    samples = [
        {
            "prompt": p,
            "greedy": generate_continuation(best_model, bundle.src_vocab, p, device, temperature=0.0),
            "sampled_t08": generate_continuation(best_model, bundle.src_vocab, p, device, temperature=0.8),
        }
        for p in prompts
    ]

    save_metrics_csv(comparison_rows, agg_dirs.tables / "lm_comparison.csv")
    save_metrics_csv(samples, agg_dirs.tables / "lm_generation_samples.csv")
    _plot_lm_comparisons(histories, step_grads, comparison_rows, agg_dirs.figures)

    summary: dict[str, Any] = {
        "smoke": smoke,
        "selected_model": best_name,
        "selection_criterion": "val_perplexity (minimisation sur validation)",
        "val_metrics": best_val,
        "test_metrics": best_test,
        "bigram_val": bigram_val,
        "bigram_test": bigram_test,
        "best_checkpoint_path": str(best_result.best_checkpoint_path),
        "num_parameters": best_result.summary["num_parameters_total"],
        "training_time_sec": best_result.summary["training_time_sec"],
        "all_models": comparison_rows,
        "generation_samples": samples,
        "dataset_stats": bundle.stats,
        "device_info": best_result.summary["device_info"],
    }
    save_json(summary, agg_dirs.logs / "part3_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution de la Partie III (modèles de langage).")
    parser.add_argument("--config", type=str, default=None, help="Fichier YAML d'une expérience unique.")
    parser.add_argument("--all", action="store_true", help="Lance toutes les expériences comparatives.")
    parser.add_argument("--smoke", action="store_true", help="Exécution rapide de vérification.")
    args = parser.parse_args()

    if args.all or args.config is None:
        summary = run_all_part3(smoke=args.smoke)
        print(
            f"[Partie III] Meilleur modèle (val) : {summary['selected_model']} | "
            f"val PPL={summary['val_metrics']['perplexity']:.2f} | "
            f"test PPL={summary['test_metrics']['perplexity']:.2f}"
        )
    else:
        cfg = load_config(args.config)
        _, result, val_eval, _ = run_single_lm(cfg, smoke=args.smoke)
        print(
            f"[{cfg['experiment_name']}] val PPL={val_eval['perplexity']:.2f} | "
            f"best_epoch={result.summary['best_epoch']}"
        )


if __name__ == "__main__":
    main()
