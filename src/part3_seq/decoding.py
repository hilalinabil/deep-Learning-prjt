"""Stratégies de décodage (glouton, beam search) et évaluation BLEU."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from src.part3_seq.models import EncoderDecoderSeq2Seq
from src.part3_seq.vocab import Vocab


@torch.no_grad()
def greedy_decode(
    model: EncoderDecoderSeq2Seq,
    src_ids: torch.Tensor,
    src_valid_len: torch.Tensor,
    tgt_vocab: Vocab,
    max_len: int = 20,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Décodage glouton auto-régressif pour une phrase source unique.

    À chaque pas ``t``, sélectionne ``y_t = argmax P(y | y_<t, x)``.
    """
    model.eval()
    src = src_ids.to(device).unsqueeze(0) if src_ids.ndim == 1 else src_ids.to(device)
    s_len = src_valid_len.to(device).unsqueeze(0) if src_valid_len.ndim == 0 else src_valid_len.to(device)

    hidden, context = model.encode(src, s_len)
    dec_input = torch.tensor([[tgt_vocab.bos_idx]], dtype=torch.long, device=device)

    pred_indices: list[int] = []
    for _ in range(max_len):
        logits, hidden = model.decoder(dec_input, hidden, context)
        next_idx = int(logits[:, -1, :].argmax(dim=-1).item())
        if next_idx == tgt_vocab.eos_idx:
            break
        pred_indices.append(next_idx)
        dec_input = torch.tensor([[next_idx]], dtype=torch.long, device=device)

    return tgt_vocab.to_tokens(pred_indices, stop_at_eos=True, skip_special=True)


@torch.no_grad()
def beam_search_decode(
    model: EncoderDecoderSeq2Seq,
    src_ids: torch.Tensor,
    src_valid_len: torch.Tensor,
    tgt_vocab: Vocab,
    beam_size: int = 3,
    length_penalty_alpha: float = 0.6,
    max_len: int = 20,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Décodage par recherche en faisceau (beam search) avec pénalisation de longueur.

    Score normalisé (cf. fiche de synthèse §11.5) :
        score(y) = (1 / T^alpha) * sum_{t=1}^T log P(y_t | y_<t, x)
    """
    if beam_size <= 1:
        return greedy_decode(model, src_ids, src_valid_len, tgt_vocab, max_len=max_len, device=device)

    model.eval()
    src = src_ids.to(device).unsqueeze(0) if src_ids.ndim == 1 else src_ids.to(device)
    s_len = src_valid_len.to(device).unsqueeze(0) if src_valid_len.ndim == 0 else src_valid_len.to(device)

    hidden, context = model.encode(src, s_len)

    # Chaque hypothèse : (tokens_sans_bos, log_prob_cumulée, état_caché, terminée)
    beams: list[tuple[list[int], float, torch.Tensor, bool]] = [([], 0.0, hidden, False)]
    completed: list[tuple[list[int], float]] = []

    def _norm_score(log_prob: float, length: int) -> float:
        denom = max(length, 1) ** length_penalty_alpha if length_penalty_alpha > 0.0 else 1.0
        return log_prob / denom

    for _ in range(max_len):
        candidates: list[tuple[list[int], float, torch.Tensor, bool]] = []
        active_indices: list[int] = []
        for idx, (tokens, log_p, h_state, done) in enumerate(beams):
            if done:
                completed.append((tokens, log_p))
            else:
                active_indices.append(idx)

        if not active_indices:
            break

        # Évaluation vectorisée de toutes les hypothèses actives en un seul lot
        last_tokens = [
            beams[i][0][-1] if beams[i][0] else tgt_vocab.bos_idx
            for i in active_indices
        ]
        dec_input = torch.tensor(last_tokens, dtype=torch.long, device=device).unsqueeze(1)
        h_batch = torch.cat([beams[i][2] for i in active_indices], dim=1)
        ctx_batch = context.expand(len(active_indices), -1)

        logits, h_next = model.decoder(dec_input, h_batch, ctx_batch)
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1)

        k_expand = min(beam_size, log_probs.size(-1))
        top_vals, top_idxs = torch.topk(log_probs, k=k_expand, dim=-1)

        for row_idx, beam_idx in enumerate(active_indices):
            tokens, cum_log_p, _, _ = beams[beam_idx]
            h_single = h_next[:, row_idx : row_idx + 1, :]
            for j in range(k_expand):
                tok_id = int(top_idxs[row_idx, j].item())
                score = cum_log_p + float(top_vals[row_idx, j].item())
                if tok_id == tgt_vocab.eos_idx:
                    completed.append((tokens, score))
                else:
                    candidates.append((tokens + [tok_id], score, h_single, False))

        if not candidates:
            break

        candidates.sort(
            key=lambda item: _norm_score(item[1], len(item[0])),
            reverse=True,
        )
        beams = candidates[:beam_size]
        if len(completed) >= beam_size * 2:
            break

    # Inclure les faisceaux non terminés si aucune hypothèse n'a émis <eos>
    for tokens, log_p, _, done in beams:
        if not done:
            completed.append((tokens, log_p))

    completed.sort(
        key=lambda item: _norm_score(item[1], len(item[0])),
        reverse=True,
    )
    best_tokens = completed[0][0] if completed else []
    return tgt_vocab.to_tokens(best_tokens, stop_at_eos=True, skip_special=True)


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def compute_bleu_details(
    references: Sequence[Sequence[str]],
    candidates: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: bool = True,
) -> dict[str, float]:
    """Calcule le score BLEU de corpus (Papineni et al.) et les précisions n-grammes.

    Formule :
        BLEU = BP * exp( (1/N) * sum_{n=1}^N log p_n )
    où BP = exp(1 - r / c) si c < r sinon 1.
    """
    if len(references) != len(candidates):
        raise ValueError("Le nombre de références et d'hypothèses doit être identique.")
    if not references:
        return {"bleu": 0.0, "bp": 0.0, "len_ratio": 0.0, **{f"p{n}": 0.0 for n in range(1, max_n + 1)}}

    clipped = [0] * max_n
    totals = [0] * max_n
    ref_len = 0
    cand_len = 0

    for ref, cand in zip(references, candidates):
        ref_len += len(ref)
        cand_len += len(cand)
        for n in range(1, max_n + 1):
            cand_ng = _ngram_counts(cand, n)
            ref_ng = _ngram_counts(ref, n)
            totals[n - 1] += sum(cand_ng.values())
            for ng, cnt in cand_ng.items():
                clipped[n - 1] += min(cnt, ref_ng.get(ng, 0))

    if cand_len == 0:
        return {"bleu": 0.0, "bp": 0.0, "len_ratio": 0.0, **{f"p{n}": 0.0 for n in range(1, max_n + 1)}}

    bp = 1.0 if cand_len > ref_len else math.exp(1.0 - (ref_len / cand_len))

    precisions: list[float] = []
    log_sum = 0.0
    for n in range(max_n):
        if smooth:
            p_n = (clipped[n] + 1.0) / (totals[n] + 1.0) if totals[n] > 0 else 1e-12
        else:
            p_n = (clipped[n] / totals[n]) if totals[n] > 0 else 0.0
        precisions.append(p_n)
        if p_n <= 0.0:
            log_sum = float("-inf")
        elif log_sum != float("-inf"):
            log_sum += math.log(p_n)

    bleu = 0.0 if log_sum == float("-inf") else bp * math.exp(log_sum / max_n)
    out = {
        "bleu": float(bleu),
        "bp": float(bp),
        "len_ratio": float(cand_len / max(ref_len, 1)),
    }
    for n, p_n in enumerate(precisions, start=1):
        out[f"p{n}"] = float(p_n)
    return out


def compute_bleu(
    reference: Sequence[str],
    candidate: Sequence[str],
    max_n: int = 4,
    smooth: bool = True,
) -> float:
    """Calcule le score BLEU pour une paire (référence, hypothèse)."""
    return compute_bleu_details([reference], [candidate], max_n=max_n, smooth=smooth)["bleu"]
