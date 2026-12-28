"""Gestion du vocabulaire et des tokens spéciaux pour les modèles séquentiels."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


class Vocab:
    """Vocabulaire bidirectionnel mot <-> indice, ajusté sur l'entraînement seul."""

    def __init__(
        self,
        tokens: Iterable[Sequence[str]] | None = None,
        min_freq: int = 2,
        reserved_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        self.min_freq = int(min_freq)
        self.idx_to_token: list[str] = list(reserved_tokens)
        self.token_to_idx: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.idx_to_token)
        }
        self.token_freqs: list[tuple[str, int]] = []

        if tokens is not None:
            counter: Counter[str] = Counter()
            for seq in tokens:
                counter.update(seq)
            self.token_freqs = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
            for tok, freq in self.token_freqs:
                if freq < self.min_freq:
                    break
                if tok not in self.token_to_idx:
                    self.token_to_idx[tok] = len(self.idx_to_token)
                    self.idx_to_token.append(tok)

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def __getitem__(self, tokens: str | Sequence[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self.token_to_idx.get(tokens, self.unk_idx)
        return [self.token_to_idx.get(tok, self.unk_idx) for tok in tokens]

    @property
    def pad_idx(self) -> int:
        return self.token_to_idx[PAD_TOKEN]

    @property
    def bos_idx(self) -> int:
        return self.token_to_idx[BOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        return self.token_to_idx[EOS_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.token_to_idx[UNK_TOKEN]

    def to_indices(self, tokens: Sequence[str]) -> list[int]:
        """Convertit une séquence de tokens en indices entiers."""
        return [self.token_to_idx.get(tok, self.unk_idx) for tok in tokens]

    def to_tokens(
        self,
        indices: Sequence[int],
        stop_at_eos: bool = False,
        skip_special: bool = False,
    ) -> list[str]:
        """Convertit une séquence d'indices en tokens."""
        result: list[str] = []
        special = set(SPECIAL_TOKENS)
        for idx in indices:
            i = int(idx)
            tok = self.idx_to_token[i] if 0 <= i < len(self.idx_to_token) else UNK_TOKEN
            if stop_at_eos and tok == EOS_TOKEN:
                break
            if skip_special and tok in special:
                continue
            result.append(tok)
        return result

    def to_dict(self) -> dict[str, Any]:
        """Sérialise le vocabulaire en dictionnaire JSON-compatible."""
        return {
            "min_freq": self.min_freq,
            "idx_to_token": list(self.idx_to_token),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Vocab:
        """Reconstruit un vocabulaire à partir d'un dictionnaire sérialisé."""
        vocab = cls(tokens=None, min_freq=int(payload.get("min_freq", 1)), reserved_tokens=())
        vocab.idx_to_token = list(payload["idx_to_token"])
        vocab.token_to_idx = {tok: idx for idx, tok in enumerate(vocab.idx_to_token)}
        return vocab
