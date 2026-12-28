"""Préparation du corpus parallèle Tatoeba (fra-eng) pour LM et Seq2Seq.

Fonctionnalités :
- nettoyage et tokenisation adaptés au français et à l'anglais ;
- déduplication stricte sur la phrase française source (zéro fuite entre splits) ;
- découpage reproductible apprentissage / validation / test ;
- construction des vocabulaires uniquement sur l'ensemble d'apprentissage ;
- padding, masquage et perte d'entropie croisée masquée explicite.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.part3_seq.vocab import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, Vocab

_FR_ELISION_RE = re.compile(
    r"\b(l|d|j|n|s|m|t|c|qu|jusqu|lorsqu|puisqu)'(?=[a-zàâäéèêëîïôöùûüÿçœæ])",
    flags=re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"([.!?,;:()\"])")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalise les espaces insécables, apostrophes typographiques et la casse."""
    s = text.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2019", "'")
    s = s.replace("\u2018", "'").replace("«", '"').replace("»", '"')
    s = s.lower().strip()
    return _SPACE_RE.sub(" ", s)


def tokenize_fr(text: str) -> list[str]:
    """Tokenise une phrase française en séparant la ponctuation et les élisions."""
    s = normalize_text(text)
    s = _FR_ELISION_RE.sub(r"\1' ", s)
    s = _PUNCT_RE.sub(r" \1 ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s.split() if s else []


def tokenize_en(text: str) -> list[str]:
    """Tokenise une phrase anglaise en séparant la ponctuation."""
    s = normalize_text(text)
    s = _PUNCT_RE.sub(r" \1 ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s.split() if s else []


def detokenize(tokens: list[str]) -> str:
    """Recompose une phrase lisible à partir d'une liste de tokens."""
    if not tokens:
        return ""
    out: list[str] = []
    for tok in tokens:
        if tok in {".", ",", "!", "?", ";", ":", ")"} and out:
            out[-1] = out[-1] + tok
        elif out and out[-1].endswith("'"):
            out[-1] = out[-1] + tok
        else:
            out.append(tok)
    return " ".join(out)


def truncate_pad(line: list[int], num_steps: int, padding_token: int) -> list[int]:
    """Tronque ou complète une séquence d'indices jusqu'à ``num_steps``."""
    if len(line) > num_steps:
        return line[:num_steps]
    return line + [padding_token] * (num_steps - len(line))


def sequence_mask(
    X: torch.Tensor,
    valid_len: torch.Tensor,
    value: float = 0.0,
) -> torch.Tensor:
    """Masque les positions ``>= valid_len`` le long de la dimension temporelle."""
    maxlen = X.size(1)
    mask = torch.arange(maxlen, dtype=torch.float32, device=X.device)[None, :] < valid_len[:, None]
    out = X.clone()
    out[~mask] = value
    return out


def masked_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_len: torch.Tensor,
) -> torch.Tensor:
    """Calcule l'entropie croisée masquée moyenne sur les tokens valides.

    Correspond exactement à :
        L_masquée = sum(m_t * l_t) / sum(m_t)
    où ``m_t = 1`` si ``t < valid_len`` et ``0`` sinon.

    Args:
        logits: Tenseur de forme ``(B, T, V)``.
        targets: Tenseur d'indices cibles de forme ``(B, T)``.
        valid_len: Longueurs valides par séquence de forme ``(B,)``.
    """
    bsz, steps, vocab_size = logits.shape
    per_token = F.cross_entropy(
        logits.reshape(bsz * steps, vocab_size),
        targets.reshape(bsz * steps),
        reduction="none",
    ).reshape(bsz, steps)
    weights = (
        torch.arange(steps, device=logits.device)[None, :] < valid_len[:, None]
    ).to(per_token.dtype)
    denom = weights.sum().clamp_min(1.0)
    return (per_token * weights).sum() / denom


def compute_unk_rate(sequences: list[list[str]], vocab: Vocab) -> float:
    """Calcule la fraction de tokens hors vocabulaire (mappés vers ``<unk>``)."""
    total = 0
    unk = 0
    for seq in sequences:
        for tok in seq:
            total += 1
            if tok not in vocab.token_to_idx:
                unk += 1
    return float(unk / max(total, 1))


def load_tatoeba_pairs(
    data_path: str | Path = "data/tatoeba/fra-eng/fra.txt",
    min_tokens: int = 2,
    max_tokens: int = 12,
    max_pairs: int | None = 25000,
    seed: int = 42,
) -> tuple[list[tuple[list[str], list[str]]], dict[str, Any]]:
    """Charge, nettoie, filtre et déduplique les paires (français, anglais).

    La déduplication est réalisée sur la phrase française normalisée/tokenisée
    afin d'empêcher toute fuite d'une même phrase source entre train, val et test.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus Tatoeba introuvable : {path}. "
            "Téléchargez fra-eng.zip et extrayez fra.txt dans data/tatoeba/fra-eng/."
        )

    raw_count = 0
    seen_fr: set[tuple[str, ...]] = set()
    kept: list[tuple[list[str], list[str]]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw_count += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            eng_raw, fra_raw = parts[0], parts[1]
            fr_tok = tokenize_fr(fra_raw)
            en_tok = tokenize_en(eng_raw)
            if not (min_tokens <= len(fr_tok) <= max_tokens):
                continue
            if not (min_tokens <= len(en_tok) <= max_tokens):
                continue
            fr_key = tuple(fr_tok)
            if fr_key in seen_fr:
                continue
            seen_fr.add(fr_key)
            kept.append((fr_tok, en_tok))

    unique_filtered_count = len(kept)
    rng = random.Random(seed)
    rng.shuffle(kept)

    if max_pairs is not None and len(kept) > max_pairs:
        kept = kept[:max_pairs]

    stats: dict[str, Any] = {
        "data_path": str(path),
        "raw_lines": raw_count,
        "unique_filtered_pairs": unique_filtered_count,
        "selected_pairs": len(kept),
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "seed": seed,
        "mean_fr_len": round(sum(len(fr) for fr, _ in kept) / max(len(kept), 1), 2),
        "mean_en_len": round(sum(len(en) for _, en in kept) / max(len(kept), 1), 2),
    }
    return kept, stats


class LMDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Jeu de données pour modèle de langage auto-régressif sur le français."""

    def __init__(
        self,
        sequences: list[list[str]],
        vocab: Vocab,
        num_steps: int,
    ) -> None:
        self.num_steps = int(num_steps)
        self.inputs: list[list[int]] = []
        self.targets: list[list[int]] = []
        self.valid_lens: list[int] = []

        for tokens in sequences:
            indices = vocab.to_indices(tokens)
            inp = [vocab.bos_idx] + indices
            tgt = indices + [vocab.eos_idx]
            valid_len = min(len(tgt), self.num_steps)
            self.inputs.append(truncate_pad(inp, self.num_steps, vocab.pad_idx))
            self.targets.append(truncate_pad(tgt, self.num_steps, vocab.pad_idx))
            self.valid_lens.append(valid_len)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.inputs[idx], dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.long),
            torch.tensor(self.valid_lens[idx], dtype=torch.long),
        )


class Seq2SeqDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """Jeu de données parallèle français -> anglais pour l'architecture Seq2Seq."""

    def __init__(
        self,
        pairs: list[tuple[list[str], list[str]]],
        src_vocab: Vocab,
        tgt_vocab: Vocab,
        src_num_steps: int,
        tgt_num_steps: int,
    ) -> None:
        self.src_arrays: list[list[int]] = []
        self.src_valid_lens: list[int] = []
        self.tgt_in_arrays: list[list[int]] = []
        self.tgt_out_arrays: list[list[int]] = []
        self.tgt_valid_lens: list[int] = []

        for fr_tok, en_tok in pairs:
            src_ids = src_vocab.to_indices(fr_tok) + [src_vocab.eos_idx]
            src_valid = min(len(src_ids), src_num_steps)

            en_ids = tgt_vocab.to_indices(en_tok)
            tgt_in = [tgt_vocab.bos_idx] + en_ids
            tgt_out = en_ids + [tgt_vocab.eos_idx]
            tgt_valid = min(len(tgt_out), tgt_num_steps)

            self.src_arrays.append(truncate_pad(src_ids, src_num_steps, src_vocab.pad_idx))
            self.src_valid_lens.append(src_valid)
            self.tgt_in_arrays.append(truncate_pad(tgt_in, tgt_num_steps, tgt_vocab.pad_idx))
            self.tgt_out_arrays.append(truncate_pad(tgt_out, tgt_num_steps, tgt_vocab.pad_idx))
            self.tgt_valid_lens.append(tgt_valid)

    def __len__(self) -> int:
        return len(self.src_arrays)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.src_arrays[idx], dtype=torch.long),
            torch.tensor(self.src_valid_lens[idx], dtype=torch.long),
            torch.tensor(self.tgt_in_arrays[idx], dtype=torch.long),
            torch.tensor(self.tgt_out_arrays[idx], dtype=torch.long),
            torch.tensor(self.tgt_valid_lens[idx], dtype=torch.long),
        )


@dataclass
class TatoebaBundle:
    """Contient les découpages, vocabulaires, statistiques et DataLoaders."""

    train_pairs: list[tuple[list[str], list[str]]]
    val_pairs: list[tuple[list[str], list[str]]]
    test_pairs: list[tuple[list[str], list[str]]]
    src_vocab: Vocab
    tgt_vocab: Vocab
    src_num_steps: int
    tgt_num_steps: int
    stats: dict[str, Any]
    lm_train_loader: DataLoader[Any]
    lm_val_loader: DataLoader[Any]
    lm_test_loader: DataLoader[Any]
    s2s_train_loader: DataLoader[Any]
    s2s_val_loader: DataLoader[Any]
    s2s_test_loader: DataLoader[Any]


def prepare_tatoeba_data(
    data_path: str | Path = "data/tatoeba/fra-eng/fra.txt",
    min_tokens: int = 2,
    max_tokens: int = 12,
    max_pairs: int | None = 25000,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    min_freq: int = 2,
    batch_size: int = 128,
    seed: int = 42,
    smoke: bool = False,
) -> TatoebaBundle:
    """Prépare le corpus Tatoeba partagé entre les parties III (LM) et IV (Seq2Seq)."""
    if smoke:
        max_pairs = 600
        batch_size = 32
        min_freq = 1

    pairs, load_stats = load_tatoeba_pairs(
        data_path=data_path,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        max_pairs=max_pairs,
        seed=seed,
    )

    n_total = len(pairs)
    n_test = max(1, int(round(n_total * test_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    n_train = n_total - n_val - n_test

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train : n_train + n_val]
    test_pairs = pairs[n_train + n_val :]

    train_fr = [fr for fr, _ in train_pairs]
    val_fr = [fr for fr, _ in val_pairs]
    test_fr = [fr for fr, _ in test_pairs]
    train_en = [en for _, en in train_pairs]
    val_en = [en for _, en in val_pairs]
    test_en = [en for _, en in test_pairs]

    # Vocabulaires ajustés STRICTEMENT sur l'ensemble d'apprentissage
    src_vocab = Vocab(train_fr, min_freq=min_freq)
    tgt_vocab = Vocab(train_en, min_freq=min_freq)

    num_steps = max_tokens + 1  # place pour <bos> ou <eos>

    lm_train_ds = LMDataset(train_fr, src_vocab, num_steps=num_steps)
    lm_val_ds = LMDataset(val_fr, src_vocab, num_steps=num_steps)
    lm_test_ds = LMDataset(test_fr, src_vocab, num_steps=num_steps)

    s2s_train_ds = Seq2SeqDataset(train_pairs, src_vocab, tgt_vocab, num_steps, num_steps)
    s2s_val_ds = Seq2SeqDataset(val_pairs, src_vocab, tgt_vocab, num_steps, num_steps)
    s2s_test_ds = Seq2SeqDataset(test_pairs, src_vocab, tgt_vocab, num_steps, num_steps)

    gen = torch.Generator().manual_seed(seed)
    lm_train_loader = DataLoader(lm_train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    lm_val_loader = DataLoader(lm_val_ds, batch_size=batch_size, shuffle=False)
    lm_test_loader = DataLoader(lm_test_ds, batch_size=batch_size, shuffle=False)

    gen2 = torch.Generator().manual_seed(seed)
    s2s_train_loader = DataLoader(s2s_train_ds, batch_size=batch_size, shuffle=True, generator=gen2)
    s2s_val_loader = DataLoader(s2s_val_ds, batch_size=batch_size, shuffle=False)
    s2s_test_loader = DataLoader(s2s_test_ds, batch_size=batch_size, shuffle=False)

    stats: dict[str, Any] = {
        **load_stats,
        "smoke": smoke,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "num_steps": num_steps,
        "min_freq": min_freq,
        "batch_size": batch_size,
        "special_tokens": [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN],
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "src_unk_rate_val": round(compute_unk_rate(val_fr, src_vocab), 4),
        "src_unk_rate_test": round(compute_unk_rate(test_fr, src_vocab), 4),
        "tgt_unk_rate_val": round(compute_unk_rate(val_en, tgt_vocab), 4),
        "tgt_unk_rate_test": round(compute_unk_rate(test_en, tgt_vocab), 4),
        "sample_pairs": [
            {"fr": detokenize(fr), "en": detokenize(en)}
            for fr, en in train_pairs[:5]
        ],
    }

    return TatoebaBundle(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        src_num_steps=num_steps,
        tgt_num_steps=num_steps,
        stats=stats,
        lm_train_loader=lm_train_loader,
        lm_val_loader=lm_val_loader,
        lm_test_loader=lm_test_loader,
        s2s_train_loader=s2s_train_loader,
        s2s_val_loader=s2s_val_loader,
        s2s_test_loader=s2s_test_loader,
    )
