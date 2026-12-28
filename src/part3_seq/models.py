"""Architectures séquentielles PyTorch : RNN, LSTM, GRU et Seq2Seq.

Les modèles respectent la séparation stricte : aucun accès fichier ni tracé.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import nn


class RecurrentLanguageModel(nn.Module):
    """Modèle de langage neuronal paramétrable (RNN simple, LSTM ou GRU)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 1,
        cell_type: str = "gru",
        dropout: float = 0.0,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        cell = cell_type.lower()
        if cell not in {"rnn", "lstm", "gru"}:
            raise ValueError(f"cell_type non supporté : {cell_type!r} (attendu: rnn, lstm, gru).")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.emb_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls: dict[str, type[nn.RNNBase]] = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }
        self.rnn = rnn_cls[cell](
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )
        self.out_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        """Calcule les logits de prédiction du prochain token pour chaque pas ``t``.

        Args:
            x: Indices de tokens ``(B, T)``.
            state: État caché initial optionnel.

        Returns:
            ``(logits, new_state)`` où ``logits`` a la forme ``(B, T, V)``.
        """
        emb = self.emb_dropout(self.embedding(x))
        outputs, new_state = self.rnn(emb, state)
        logits = self.head(self.out_dropout(outputs))
        return logits, new_state


class Seq2SeqEncoder(nn.Module):
    """Encodeur récurrent GRU pour la traduction automatique."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.emb_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )

    def forward(
        self,
        src: torch.Tensor,
        src_valid_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode une phrase source.

        Si ``src_valid_len`` est fourni, ``pack_padded_sequence`` garantit que
        l'état final ``hidden`` correspond exactement au dernier token réel
        et non aux tokens ``<pad>``.
        """
        emb = self.emb_dropout(self.embedding(src))
        if src_valid_len is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                emb,
                src_valid_len.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, hidden = self.rnn(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=src.size(1),
            )
        else:
            outputs, hidden = self.rnn(emb)
        return outputs, hidden


class Seq2SeqDecoder(nn.Module):
    """Décodeur conditionnel GRU recevant le vecteur de contexte à chaque pas."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.emb_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = nn.GRU(
            input_size=embed_dim + hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=rnn_dropout,
        )
        self.out_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        tgt_in: torch.Tensor,
        hidden: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Décode une séquence ou un pas unique en conditionnant sur ``context``.

        Args:
            tgt_in: Tokens d'entrée ``(B, T)``.
            hidden: État caché courant ``(num_layers, B, H)``.
            context: Vecteur contexte fixe de l'encodeur ``(B, H)``.
        """
        emb = self.emb_dropout(self.embedding(tgt_in))
        ctx_expanded = context.unsqueeze(1).expand(-1, tgt_in.size(1), -1)
        rnn_input = torch.cat([emb, ctx_expanded], dim=-1)
        outputs, new_hidden = self.rnn(rnn_input, hidden)
        logits = self.head(self.out_dropout(outputs))
        return logits, new_hidden


class EncoderDecoderSeq2Seq(nn.Module):
    """Architecture encodeur-décodeur GRU complète avec teacher forcing réglable."""

    def __init__(
        self,
        encoder: Seq2SeqEncoder,
        decoder: Seq2SeqDecoder,
        teacher_forcing_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio doit appartenir à [0, 1].")
        self.encoder = encoder
        self.decoder = decoder
        self.teacher_forcing_ratio = float(teacher_forcing_ratio)

    def encode(
        self,
        src: torch.Tensor,
        src_valid_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode la source et retourne ``(hidden_state, context_vector)``."""
        _, enc_hidden = self.encoder(src, src_valid_len)
        context = enc_hidden[-1]
        return enc_hidden, context

    def forward(
        self,
        src: torch.Tensor,
        src_valid_len: torch.Tensor | None,
        tgt_in: torch.Tensor,
        teacher_forcing_ratio: float | None = None,
    ) -> torch.Tensor:
        """Passe avant complète en mode entraînement ou évaluation.

        Lorsque ``tf_ratio == 1.0`` (teacher forcing pur), tous les pas sont
        calculés en une seule passe vectorisée rapide. Sinon, on déroule pas à pas
        en mélangeant token réel et prédiction du modèle.
        """
        tf_ratio = (
            self.teacher_forcing_ratio
            if teacher_forcing_ratio is None
            else float(teacher_forcing_ratio)
        )
        enc_hidden, context = self.encode(src, src_valid_len)

        if tf_ratio >= 1.0 or not self.training:
            logits, _ = self.decoder(tgt_in, enc_hidden, context)
            return logits

        bsz, steps = tgt_in.shape
        hidden = enc_hidden
        dec_input = tgt_in[:, :1]
        outputs: list[torch.Tensor] = []

        for t in range(steps):
            step_logits, hidden = self.decoder(dec_input, hidden, context)
            outputs.append(step_logits)
            if t + 1 < steps:
                use_teacher = random.random() < tf_ratio
                if use_teacher:
                    dec_input = tgt_in[:, t + 1 : t + 2]
                else:
                    dec_input = step_logits.argmax(dim=-1)

        return torch.cat(outputs, dim=1)


def build_language_model(model_cfg: dict[str, Any], vocab_size: int, padding_idx: int) -> RecurrentLanguageModel:
    """Construit un modèle de langage à partir de la section ``model`` d'une config."""
    return RecurrentLanguageModel(
        vocab_size=vocab_size,
        embed_dim=int(model_cfg.get("embed_dim", 128)),
        hidden_size=int(model_cfg.get("hidden_size", 256)),
        num_layers=int(model_cfg.get("num_layers", 1)),
        cell_type=str(model_cfg.get("cell_type", "gru")),
        dropout=float(model_cfg.get("dropout", 0.0)),
        padding_idx=padding_idx,
    )


def build_seq2seq_model(
    model_cfg: dict[str, Any],
    src_vocab_size: int,
    tgt_vocab_size: int,
    src_pad_idx: int,
    tgt_pad_idx: int,
) -> EncoderDecoderSeq2Seq:
    """Construit un modèle Seq2Seq GRU à partir de la section ``model`` d'une config."""
    embed_dim = int(model_cfg.get("embed_dim", 128))
    hidden_size = int(model_cfg.get("hidden_size", 256))
    num_layers = int(model_cfg.get("num_layers", 2))
    dropout = float(model_cfg.get("dropout", 0.2))
    tf_ratio = float(model_cfg.get("teacher_forcing_ratio", 1.0))

    encoder = Seq2SeqEncoder(
        vocab_size=src_vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        padding_idx=src_pad_idx,
    )
    decoder = Seq2SeqDecoder(
        vocab_size=tgt_vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        padding_idx=tgt_pad_idx,
    )
    return EncoderDecoderSeq2Seq(encoder, decoder, teacher_forcing_ratio=tf_ratio)
