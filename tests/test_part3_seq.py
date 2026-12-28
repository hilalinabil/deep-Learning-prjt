"""Tests automatisés pour les parties III (LM) et IV (Seq2Seq)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.common import count_parameters
from src.part3_seq import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    EncoderDecoderSeq2Seq,
    RecurrentLanguageModel,
    Seq2SeqDecoder,
    Seq2SeqEncoder,
    Vocab,
    beam_search_decode,
    compute_bleu,
    compute_bleu_details,
    detokenize,
    greedy_decode,
    masked_cross_entropy_loss,
    prepare_tatoeba_data,
    sequence_mask,
    tokenize_en,
    tokenize_fr,
    truncate_pad,
)
from src.part3_seq.run_lm import run_all_part3
from src.part3_seq.run_seq2seq import run_all_part4


def test_vocab_special_tokens_and_roundtrip() -> None:
    seqs = [["je", "suis", "la"], ["je", "vais", "bien"], ["bonjour"]]
    vocab = Vocab(seqs, min_freq=2)
    assert vocab.idx_to_token[:4] == [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
    assert vocab["je"] >= 4
    assert vocab["bonjour"] == vocab.unk_idx
    assert vocab["inconnu"] == vocab.unk_idx

    restored = Vocab.from_dict(vocab.to_dict())
    assert restored.idx_to_token == vocab.idx_to_token
    indices = vocab.to_indices(["je", "bonjour", EOS_TOKEN, "la"])
    assert vocab.to_tokens(indices, stop_at_eos=True, skip_special=True) == ["je"]


def test_tokenization_and_detokenization() -> None:
    fr = tokenize_fr("J'aime l'école\u202f! C’est super.")
    assert fr == ["j'", "aime", "l'", "école", "!", "c'", "est", "super", "."]
    assert detokenize(fr) == "j'aime l'école! c'est super."

    en = tokenize_en("I don't know, really!")
    assert en == ["i", "don't", "know", ",", "really", "!"]


def test_truncate_pad_and_masked_ce_equivalence() -> None:
    assert truncate_pad([1, 2, 3], 5, 0) == [1, 2, 3, 0, 0]
    assert truncate_pad([1, 2, 3, 4], 2, 0) == [1, 2]

    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    masked = sequence_mask(x, torch.tensor([2, 1]), value=-1.0)
    assert torch.equal(masked, torch.tensor([[1.0, 2.0, -1.0], [4.0, -1.0, -1.0]]))

    torch.manual_seed(0)
    logits = torch.randn(4, 6, 11)
    targets = torch.randint(1, 11, (4, 6))
    valid_len = torch.tensor([6, 4, 2, 5])
    for i, vl in enumerate(valid_len.tolist()):
        targets[i, vl:] = 0  # pad_idx = 0

    loss_custom = masked_cross_entropy_loss(logits, targets, valid_len)
    loss_pt = F.cross_entropy(logits.view(-1, 11), targets.view(-1), ignore_index=0)
    assert torch.allclose(loss_custom, loss_pt, atol=1e-6)


def test_lm_models_shapes_and_param_ordering() -> None:
    x = torch.randint(0, 50, (8, 10))
    params = {}
    for cell in ("rnn", "gru", "lstm"):
        model = RecurrentLanguageModel(
            vocab_size=50, embed_dim=16, hidden_size=32, num_layers=1, cell_type=cell
        )
        logits, state = model(x)
        assert logits.shape == (8, 10, 50)
        if cell == "lstm":
            assert isinstance(state, tuple) and state[0].shape == (1, 8, 32)
        else:
            assert isinstance(state, torch.Tensor) and state.shape == (1, 8, 32)
        params[cell] = count_parameters(model)
    assert params["rnn"] < params["gru"] < params["lstm"]


def test_seq2seq_padding_invariance_and_decoding() -> None:
    torch.manual_seed(7)
    vocab = Vocab([["a", "b", "c", "d", "e"]], min_freq=1)
    enc = Seq2SeqEncoder(len(vocab), embed_dim=8, hidden_size=12, num_layers=2, dropout=0.0)
    dec = Seq2SeqDecoder(len(vocab), embed_dim=8, hidden_size=12, num_layers=2, dropout=0.0)
    model = EncoderDecoderSeq2Seq(enc, dec, teacher_forcing_ratio=1.0)
    model.eval()

    src1 = torch.tensor([[4, 5, 2, 0, 0]])
    src2 = torch.tensor([[4, 5, 2, 7, 8]])  # bruit dans la zone censée être ignorée
    src_len = torch.tensor([3])
    _, ctx1 = model.encode(src1, src_len)
    _, ctx2 = model.encode(src2, src_len)
    assert torch.allclose(ctx1, ctx2, atol=1e-6)

    tgt_in = torch.tensor([[vocab.bos_idx, 4, 5, 6]])
    logits = model(src1, src_len, tgt_in)
    assert logits.shape == (1, 4, len(vocab))

    g_tokens = greedy_decode(model, src1[0], src_len[0], vocab, max_len=6, device="cpu")
    b1_tokens = beam_search_decode(
        model, src1[0], src_len[0], vocab, beam_size=1, max_len=6, device="cpu"
    )
    b3_tokens = beam_search_decode(
        model, src1[0], src_len[0], vocab, beam_size=3, length_penalty_alpha=0.6, max_len=6, device="cpu"
    )
    assert g_tokens == b1_tokens
    assert all(tok not in {PAD_TOKEN, BOS_TOKEN, EOS_TOKEN} for tok in b3_tokens)


def test_bleu_metric_properties() -> None:
    ref = ["i", "am", "very", "happy", "."]
    assert math.isclose(compute_bleu(ref, ref, smooth=False), 1.0, rel_tol=1e-6)
    short = ["i", "am"]
    details_short = compute_bleu_details([ref], [short], smooth=False)
    assert details_short["bp"] < 1.0
    disjoint = ["cat", "dog", "house", "tree", "sun"]
    assert compute_bleu(ref, disjoint, smooth=False) == 0.0


def test_tatoeba_no_source_leakage_if_present() -> None:
    if not Path("data/tatoeba/fra-eng/fra.txt").exists():
        pytest.skip("Corpus Tatoeba absent.")
    bundle = prepare_tatoeba_data(smoke=True, seed=42)
    train_fr = {tuple(fr) for fr, _ in bundle.train_pairs}
    val_fr = {tuple(fr) for fr, _ in bundle.val_pairs}
    test_fr = {tuple(fr) for fr, _ in bundle.test_pairs}
    assert train_fr.isdisjoint(val_fr)
    assert train_fr.isdisjoint(test_fr)
    assert val_fr.isdisjoint(test_fr)


def test_part3_and_part4_smoke_pipelines(tmp_path: Path) -> None:
    if not Path("data/tatoeba/fra-eng/fra.txt").exists():
        pytest.skip("Corpus Tatoeba absent.")
    s3 = run_all_part3(smoke=True, base_output_dir=tmp_path)
    assert s3["smoke"] is True
    assert s3["test_metrics"]["perplexity"] >= 1.0
    assert (tmp_path / "smoke/part3_lm/figures/gradient_clipping_effect.png").exists()
    assert (tmp_path / "smoke/part3_lm/tables/lm_comparison.csv").exists()

    s4 = run_all_part4(smoke=True, base_output_dir=tmp_path)
    assert s4["smoke"] is True
    assert 0.0 <= s4["test_greedy"]["bleu"] <= 1.0
    assert 0.0 <= s4["test_beam"]["bleu"] <= 1.0
    assert (tmp_path / "smoke/part4_seq2seq/figures/decoding_comparison.png").exists()
    assert (tmp_path / "smoke/part4_seq2seq/tables/final_test_translation.csv").exists()
