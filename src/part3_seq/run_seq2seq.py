"""Exécution expérimentale de la Partie IV — Traduction automatique Seq2Seq (fr -> en).

Couvre :
- entraînement de l'encodeur-décodeur GRU avec teacher forcing pur (ratio=1.0)
  et variante avec teacher forcing mixte (ratio=0.5) ;
- perte d'entropie croisée masquée et gradient clipping ;
- comparaison du décodage glouton et du beam search (k=3, k=5, alpha in {0.0, 0.6, 1.0}) ;
- calcul du score BLEU de corpus, des précisions n-grammes et du temps de décodage ;
- analyse de l'effet de la longueur de la phrase source (goulot d'étranglement du contexte fixe) ;
- exemples qualitatifs de traduction (réussites, cas moyens, erreurs).
"""

from __future__ import annotations

import argparse
import time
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
)
from src.part3_seq.decoding import (
    beam_search_decode,
    compute_bleu,
    compute_bleu_details,
    greedy_decode,
)
from src.part3_seq.models import EncoderDecoderSeq2Seq, build_seq2seq_model


def seq2seq_step_fn(
    model: nn.Module,
    batch: tuple[torch.Tensor, ...],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Passe avant standard pour un lot Seq2Seq."""
    del criterion
    src, src_valid_len, tgt_in, tgt_out, tgt_valid_len = (t.to(device) for t in batch)
    assert_same_device(model, src, src_valid_len, tgt_in, tgt_out, tgt_valid_len)
    logits = model(src, src_valid_len, tgt_in)
    loss = masked_cross_entropy_loss(logits, tgt_out, tgt_valid_len)
    return loss, logits, tgt_out


def evaluate_decoding(
    model: EncoderDecoderSeq2Seq,
    dataset: torch.utils.data.Dataset[Any],
    pairs: list[tuple[list[str], list[str]]],
    tgt_vocab: Any,
    device: torch.device,
    strategy: str = "greedy",
    beam_size: int = 1,
    alpha: float = 0.6,
    max_len: int = 16,
    max_samples: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Décode un sous-ensemble ou l'ensemble complet et calcule BLEU et latence."""
    model.eval()
    limit = len(pairs) if max_samples is None else min(len(pairs), max_samples)
    references: list[list[str]] = []
    candidates: list[list[str]] = []
    records: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for i in range(limit):
        src, src_valid_len, _, _, _ = dataset[i]
        fr_tok, en_ref = pairs[i]
        if strategy == "greedy" or beam_size <= 1:
            pred_tok = greedy_decode(
                model, src, src_valid_len, tgt_vocab, max_len=max_len, device=device
            )
        else:
            pred_tok = beam_search_decode(
                model,
                src,
                src_valid_len,
                tgt_vocab,
                beam_size=beam_size,
                length_penalty_alpha=alpha,
                max_len=max_len,
                device=device,
            )
        references.append(en_ref)
        candidates.append(pred_tok)
        records.append(
            {
                "index": i,
                "src_len": len(fr_tok),
                "ref_len": len(en_ref),
                "pred_len": len(pred_tok),
                "src": detokenize(fr_tok),
                "ref": detokenize(en_ref),
                "pred": detokenize(pred_tok),
                "pred_tokens": pred_tok,
                "sent_bleu": compute_bleu(en_ref, pred_tok, smooth=True),
            }
        )
    elapsed = time.perf_counter() - t0

    details = compute_bleu_details(references, candidates, max_n=4, smooth=True)
    metrics: dict[str, Any] = {
        "strategy": strategy,
        "beam_size": beam_size,
        "alpha": alpha,
        "num_samples": limit,
        "bleu": details["bleu"],
        "p1": details["p1"],
        "p2": details["p2"],
        "p3": details["p3"],
        "p4": details["p4"],
        "bp": details["bp"],
        "len_ratio": details["len_ratio"],
        "mean_pred_len": float(np.mean([r["pred_len"] for r in records])) if records else 0.0,
        "mean_ref_len": float(np.mean([r["ref_len"] for r in records])) if records else 0.0,
        "decode_time_sec": round(elapsed, 3),
        "ms_per_sentence": round(1000.0 * elapsed / max(limit, 1), 2),
    }
    return metrics, records


def _compute_bleu_by_length(
    pairs: list[tuple[list[str], list[str]]],
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Agrège le score BLEU de corpus par tranche de longueur de phrase source."""
    buckets = [(2, 4, "2–4"), (5, 7, "5–7"), (8, 9, "8–9"), (10, 12, "10–12")]
    rows: list[dict[str, Any]] = []
    for lo, hi, label in buckets:
        refs = []
        cands = []
        for rec in records:
            if lo <= rec["src_len"] <= hi:
                _, en_ref = pairs[rec["index"]]
                refs.append(en_ref)
                cands.append(rec["pred_tokens"])
        if not refs:
            continue
        bleu_val = compute_bleu_details(refs, cands, max_n=4, smooth=True)["bleu"]
        rows.append({"length_bucket": label, "count": len(refs), "bleu": round(bleu_val, 4)})
    return rows


def run_single_seq2seq(
    config: dict[str, Any],
    bundle: TatoebaBundle | None = None,
    smoke: bool = False,
    base_output_dir: str | Path = "outputs",
) -> tuple[EncoderDecoderSeq2Seq, TrainResult, TatoebaBundle]:
    """Entraîne un modèle Seq2Seq selon ``config``."""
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
    epochs = 2 if smoke else int(train_cfg.get("epochs", 25))
    lr = float(train_cfg.get("learning_rate", 0.002))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    patience = train_cfg.get("early_stopping_patience", 5)
    patience = int(patience) if patience is not None else None

    model = build_seq2seq_model(
        model_cfg,
        src_vocab_size=len(bundle.src_vocab),
        tgt_vocab_size=len(bundle.tgt_vocab),
        src_pad_idx=bundle.src_vocab.pad_idx,
        tgt_pad_idx=bundle.tgt_vocab.pad_idx,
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
        step_fn=seq2seq_step_fn,
        accuracy_fn=None,
        max_grad_norm=max_grad_norm,
        early_stopping_patience=patience,
        monitor=str(train_cfg.get("monitor", "val_loss")),
        mode=str(train_cfg.get("mode", "min")),
        log_step_grads=False,
        seed=seed,
        smoke=smoke,
    )

    result = trainer.fit(
        train_loader=bundle.s2s_train_loader,
        val_loader=bundle.s2s_val_loader,
        epochs=epochs,
        restore_best=True,
    )
    return model, result, bundle


def _plot_seq2seq_figures(
    histories: dict[str, list[dict[str, Any]]],
    decoding_rows: list[dict[str, Any]],
    length_rows_greedy: list[dict[str, Any]],
    length_rows_beam: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Produit les figures de synthèse de la Partie IV (Seq2Seq)."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Courbes d'apprentissage (perte train / val)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for name, hist in histories.items():
        epochs = [r["epoch"] for r in hist]
        label = name.replace("part4_seq2seq_", "")
        axes[0].plot(epochs, [r["train_loss"] for r in hist], marker="o", markersize=3, label=f"{label} (train)")
        axes[0].plot(epochs, [r["val_loss"] for r in hist], linestyle="--", marker="s", markersize=3, label=f"{label} (val)")
        axes[1].plot(
            epochs,
            [compute_perplexity(float(r["val_loss"])) for r in hist],
            marker="o",
            markersize=3,
            label=label,
        )
    axes[0].set_title("Perte d'entropie croisée masquée (Seq2Seq)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_title("Perplexité de validation du décodeur")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("PPL")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "seq2seq_learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Comparaison des stratégies de décodage (BLEU et latence)
    labels = [
        "Glouton" if r["strategy"] == "greedy" else f"Beam k={r['beam_size']}, α={r['alpha']}"
        for r in decoding_rows
    ]
    bleus = [r["bleu"] for r in decoding_rows]
    latencies = [r["ms_per_sentence"] for r in decoding_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    bars = axes[0].bar(labels, bleus, color=["#7f8c8d"] + ["#2980b9"] * (len(labels) - 1))
    axes[0].set_title("Score BLEU-4 sur validation selon le décodage")
    axes[0].set_ylabel("BLEU (0–1)")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, bleus):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    bars2 = axes[1].bar(labels, latencies, color="#e67e22")
    axes[1].set_title("Latence moyenne de décodage (ms / phrase)")
    axes[1].set_ylabel("ms / phrase")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars2, latencies):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(latencies) * 0.02, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "decoding_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. BLEU selon la longueur de la phrase source (goulot du vecteur contexte fixe)
    if length_rows_greedy and length_rows_beam:
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        x_labels = [r["length_bucket"] for r in length_rows_greedy]
        x = np.arange(len(x_labels))
        ax.plot(x, [r["bleu"] for r in length_rows_greedy], marker="o", linewidth=2, label="Glouton")
        ax.plot(x, [r["bleu"] for r in length_rows_beam], marker="s", linewidth=2, label="Meilleur beam search")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Longueur de la phrase source française (tokens)")
        ax.set_ylabel("BLEU-4 (corpus par tranche)")
        ax.set_title("Effet de la longueur de source sur la qualité de traduction (test)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "bleu_by_source_length.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def run_all_part4(
    smoke: bool = False,
    base_output_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Lance l'entraînement Seq2Seq, la comparaison de décodage et l'évaluation test."""
    config_paths = [
        Path("configs/part4_seq2seq_gru.yaml"),
        Path("configs/part4_seq2seq_gru_tf05.yaml"),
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

    agg_dirs = resolve_run_dirs(base_output_dir, "part4_seq2seq", smoke=smoke)
    save_json(bundle.stats, agg_dirs.logs / "dataset_stats.json")

    histories: dict[str, list[dict[str, Any]]] = {}
    model_rows: list[dict[str, Any]] = []
    trained_map: dict[str, tuple[EncoderDecoderSeq2Seq, TrainResult, dict[str, Any]]] = {}

    eval_limit = 40 if smoke else None  # évaluation complète sur tout val (2500) et test (2500) en réel

    for cfg in configs:
        name = str(cfg["experiment_name"])
        model, result, _ = run_single_seq2seq(
            cfg,
            bundle=bundle,
            smoke=smoke,
            base_output_dir=base_output_dir,
        )
        load_checkpoint(model, result.best_checkpoint_path, device=device)
        greedy_val, _ = evaluate_decoding(
            model,
            bundle.s2s_val_loader.dataset,
            bundle.val_pairs,
            bundle.tgt_vocab,
            device=device,
            strategy="greedy",
            beam_size=1,
            max_len=bundle.tgt_num_steps + 3,
            max_samples=eval_limit if smoke else 1000,
        )
        histories[name] = result.history
        trained_map[name] = (model, result, cfg)
        model_rows.append(
            {
                "experiment": name,
                "teacher_forcing_ratio": float(cfg["model"].get("teacher_forcing_ratio", 1.0)),
                "best_epoch": result.summary["best_epoch"],
                "epochs_completed": result.summary["epochs_completed"],
                "best_val_loss": round(float(result.summary["best_score"]), 4),
                "val_ppl": round(compute_perplexity(float(result.summary["best_score"])), 2),
                "val_bleu_greedy_1k": round(greedy_val["bleu"], 4),
                "num_parameters": result.summary["num_parameters_total"],
                "training_time_sec": result.summary["training_time_sec"],
            }
        )

    # Sélection du meilleur modèle sur validation (greedy BLEU sur 1000 phrases val)
    best_model_row = max(model_rows, key=lambda r: r["val_bleu_greedy_1k"])
    best_name = str(best_model_row["experiment"])
    best_model, best_result, best_cfg = trained_map[best_name]
    load_checkpoint(best_model, best_result.best_checkpoint_path, device=device)

    # Comparaison des stratégies de décodage sur validation (sous-ensemble commun de 1000 phrases val)
    val_decode_limit = 40 if smoke else 1000
    decoding_grid = [
        ("greedy", 1, 0.0),
        ("beam", 3, 0.0),
        ("beam", 3, 0.6),
        ("beam", 3, 1.0),
        ("beam", 5, 0.6),
    ]
    decoding_rows: list[dict[str, Any]] = []
    for strat, k, alpha in decoding_grid:
        m, _ = evaluate_decoding(
            best_model,
            bundle.s2s_val_loader.dataset,
            bundle.val_pairs,
            bundle.tgt_vocab,
            device=device,
            strategy=strat,
            beam_size=k,
            alpha=alpha,
            max_len=bundle.tgt_num_steps + 3,
            max_samples=val_decode_limit,
        )
        decoding_rows.append(m)

    # Sélection de la meilleure configuration beam search sur validation
    beam_rows = [r for r in decoding_rows if r["strategy"] == "beam"]
    best_beam_cfg = max(beam_rows, key=lambda r: r["bleu"])

    # Évaluation FINALE sur l'ensemble de test complet (glouton vs meilleur beam search)
    test_limit = 40 if smoke else None
    test_greedy, test_rec_greedy = evaluate_decoding(
        best_model,
        bundle.s2s_test_loader.dataset,
        bundle.test_pairs,
        bundle.tgt_vocab,
        device=device,
        strategy="greedy",
        beam_size=1,
        alpha=0.0,
        max_len=bundle.tgt_num_steps + 3,
        max_samples=test_limit,
    )
    test_beam, test_rec_beam = evaluate_decoding(
        best_model,
        bundle.s2s_test_loader.dataset,
        bundle.test_pairs,
        bundle.tgt_vocab,
        device=device,
        strategy="beam",
        beam_size=int(best_beam_cfg["beam_size"]),
        alpha=float(best_beam_cfg["alpha"]),
        max_len=bundle.tgt_num_steps + 3,
        max_samples=test_limit,
    )

    length_rows_greedy = _compute_bleu_by_length(bundle.test_pairs, test_rec_greedy)
    length_rows_beam = _compute_bleu_by_length(bundle.test_pairs, test_rec_beam)

    # Exemples qualitatifs (exact/bon, partiel, difficile)
    paired_examples: list[dict[str, Any]] = []
    for rg, rb in zip(test_rec_greedy, test_rec_beam):
        paired_examples.append(
            {
                "src_fr": rg["src"],
                "ref_en": rg["ref"],
                "pred_greedy": rg["pred"],
                "pred_beam": rb["pred"],
                "bleu_greedy": round(rg["sent_bleu"], 4),
                "bleu_beam": round(rb["sent_bleu"], 4),
                "delta_beam": round(rb["sent_bleu"] - rg["sent_bleu"], 4),
                "src_len": rg["src_len"],
            }
        )
    by_beam = sorted(paired_examples, key=lambda r: r["bleu_beam"], reverse=True)
    by_gain = sorted(paired_examples, key=lambda r: r["delta_beam"], reverse=True)
    curated_examples = (
        [{"category": "réussite", **r} for r in by_beam[:5]]
        + [{"category": "gain_beam", **r} for r in by_gain[:5]]
        + [{"category": "erreur", **r} for r in by_beam[-5:]]
    )

    save_metrics_csv(model_rows, agg_dirs.tables / "seq2seq_training_comparison.csv")
    save_metrics_csv(decoding_rows, agg_dirs.tables / "decoding_validation_comparison.csv")
    save_metrics_csv(
        [
            {"split": "test", **test_greedy},
            {"split": "test", **test_beam},
        ],
        agg_dirs.tables / "final_test_translation.csv",
    )
    save_metrics_csv(length_rows_beam, agg_dirs.tables / "bleu_by_length_test_beam.csv")
    save_metrics_csv(curated_examples, agg_dirs.tables / "qualitative_examples.csv")

    _plot_seq2seq_figures(
        histories,
        decoding_rows,
        length_rows_greedy,
        length_rows_beam,
        agg_dirs.figures,
    )

    summary: dict[str, Any] = {
        "smoke": smoke,
        "selected_model": best_name,
        "best_beam_config": {
            "beam_size": int(best_beam_cfg["beam_size"]),
            "alpha": float(best_beam_cfg["alpha"]),
            "val_bleu": best_beam_cfg["bleu"],
        },
        "test_greedy": test_greedy,
        "test_beam": test_beam,
        "models_comparison": model_rows,
        "decoding_validation": decoding_rows,
        "bleu_by_length_greedy": length_rows_greedy,
        "bleu_by_length_beam": length_rows_beam,
        "qualitative_examples": curated_examples,
        "best_checkpoint_path": str(best_result.best_checkpoint_path),
        "num_parameters": best_result.summary["num_parameters_total"],
        "training_time_sec": best_result.summary["training_time_sec"],
        "device_info": best_result.summary["device_info"],
    }
    save_json(summary, agg_dirs.logs / "part4_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution de la Partie IV (Seq2Seq fr -> en).")
    parser.add_argument("--config", type=str, default=None, help="Fichier YAML d'une expérience unique.")
    parser.add_argument("--all", action="store_true", help="Lance toutes les expériences et évaluations.")
    parser.add_argument("--smoke", action="store_true", help="Exécution rapide de vérification.")
    args = parser.parse_args()

    if args.all or args.config is None:
        summary = run_all_part4(smoke=args.smoke)
        print(
            f"[Partie IV] Modèle : {summary['selected_model']} | "
            f"test BLEU glouton={summary['test_greedy']['bleu']:.4f} | "
            f"test BLEU beam={summary['test_beam']['bleu']:.4f}"
        )
    else:
        cfg = load_config(args.config)
        _, result, _ = run_single_seq2seq(cfg, smoke=args.smoke)
        print(
            f"[{cfg['experiment_name']}] best_val_loss={result.summary['best_score']:.4f} | "
            f"best_epoch={result.summary['best_epoch']}"
        )


if __name__ == "__main__":
    main()
