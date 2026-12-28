"""Tests unitaires de la Partie II — opérations manuelles, LeNet et variantes CNN."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.common import count_parameters
from src.part2_cnn.models import (
    ConfigurableCNN,
    FashionMLP,
    LeNet,
    init_lazy_and_weights,
    trace_layer_shapes,
)
from src.part2_cnn.ops import (
    conv_output_size,
    corr2d,
    corr2d_multi_in_out,
    corr2d_multi_in_out_1x1,
    pool2d,
)


def test_worked_cross_correlation_example() -> None:
    """X=[[0,1,2],[3,4,5],[6,7,8]], K=[[0,1],[2,3]] -> [[19,25],[37,43]]."""
    X = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    K = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    Y = corr2d(X, K)
    expected = torch.tensor([[19.0, 25.0], [37.0, 43.0]])
    assert torch.equal(Y, expected)


def test_worked_pooling_examples() -> None:
    """Sur le même X avec fenêtre 2x2 : max=[[4,5],[7,8]], avg=[[2,3],[5,6]]."""
    X = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    Y_max = pool2d(X, (2, 2), mode="max")
    Y_avg = pool2d(X, (2, 2), mode="avg")
    assert torch.equal(Y_max, torch.tensor([[4.0, 5.0], [7.0, 8.0]]))
    assert torch.equal(Y_avg, torch.tensor([[2.0, 3.0], [5.0, 6.0]]))


def test_manual_ops_match_pytorch_on_random_inputs() -> None:
    """Les opérations manuelles concordent avec PyTorch sur entrées aléatoires."""
    torch.manual_seed(42)

    X2 = torch.randn(9, 11)
    K2 = torch.randn(3, 4)
    y_m = corr2d(X2, K2, padding=1, stride=2)
    y_t = F.conv2d(X2[None, None], K2[None, None], padding=1, stride=2)[0, 0]
    assert torch.allclose(y_m, y_t, atol=1e-5)

    X_mc = torch.randn(3, 8, 8)
    K_mc = torch.randn(5, 3, 3, 3)
    y_mc_m = corr2d_multi_in_out(X_mc, K_mc, padding=1, stride=1)
    y_mc_t = F.conv2d(X_mc[None], K_mc, padding=1, stride=1)[0]
    assert torch.allclose(y_mc_m, y_mc_t, atol=1e-5)

    K_1x1 = torch.randn(4, 3, 1, 1)
    y_1x1_m = corr2d_multi_in_out_1x1(X_mc, K_1x1)
    y_1x1_t = F.conv2d(X_mc[None], K_1x1)[0]
    assert torch.allclose(y_1x1_m, y_1x1_t, atol=1e-5)

    X_p = torch.randn(10, 10)
    assert torch.allclose(
        pool2d(X_p, (2, 2), mode="max", stride=2),
        F.max_pool2d(X_p[None, None], kernel_size=2, stride=2)[0, 0],
        atol=1e-6,
    )
    assert torch.allclose(
        pool2d(X_p, (2, 2), mode="avg", stride=2),
        F.avg_pool2d(X_p[None, None], kernel_size=2, stride=2)[0, 0],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("n", "k", "p", "s"),
    [
        (28, 5, 2, 1),
        (28, 5, 0, 1),
        (28, 5, 2, 2),
        (8, 3, 1, 1),
        (8, 3, 1, 2),
        (14, 5, 0, 1),
        (10, 2, 0, 2),
        (15, 4, 1, 3),
    ],
)
def test_output_size_formula_matches_pytorch(n: int, k: int, p: int, s: int) -> None:
    """La formule floor((n - k + 2p) / s) + 1 coïncide avec PyTorch."""
    expected = conv_output_size(n, k, p, s)
    x = torch.zeros(1, 1, n, n)
    w = torch.zeros(1, 1, k, k)
    actual = F.conv2d(x, w, padding=p, stride=s).shape[-1]
    assert expected == actual


def test_lenet_intermediate_shapes() -> None:
    """Vérifie les dimensions intermédiaires de LeNet : 6x28x28, 6x14x14, 16x10x10, 16x5x5, 400, 10."""
    model = init_lazy_and_weights(LeNet(num_classes=10), (1, 1, 28, 28))
    rows = trace_layer_shapes(model, (1, 1, 28, 28))
    shapes_by_name = [(r["layer"], r["output_shape"]) for r in rows]

    assert ("Conv2d", [1, 6, 28, 28]) in shapes_by_name
    assert ("AvgPool2d", [1, 6, 14, 14]) in shapes_by_name
    assert ("Conv2d", [1, 16, 10, 10]) in shapes_by_name
    assert ("AvgPool2d", [1, 16, 5, 5]) in shapes_by_name
    assert ("Flatten", [1, 400]) in shapes_by_name
    assert shapes_by_name[-1] == ("Linear", [1, 10])

    # Comptage exact des paramètres LeNet après passage factice
    expected_params = (
        (6 * 1 * 5 * 5 + 6)
        + (16 * 6 * 5 * 5 + 16)
        + (400 * 120 + 120)
        + (120 * 84 + 84)
        + (84 * 10 + 10)
    )
    assert count_parameters(model) == expected_params


def test_all_ablation_variants_and_mlp_forward() -> None:
    """Toutes les variantes d'ablation et le MLP produisent la forme (batch, 10)."""
    x = torch.randn(4, 1, 28, 28)
    configs = [
        {"padding1": 2, "stride1": 1, "pool_type": "max", "c1": 6, "c2": 16, "use_1x1": False},
        {"padding1": 0, "stride1": 1, "pool_type": "max", "c1": 6, "c2": 16, "use_1x1": False},
        {"padding1": 2, "stride1": 2, "pool_type": "max", "c1": 6, "c2": 16, "use_1x1": False},
        {"padding1": 2, "stride1": 1, "pool_type": "avg", "c1": 6, "c2": 16, "use_1x1": False},
        {"padding1": 2, "stride1": 1, "pool_type": "max", "c1": 12, "c2": 32, "use_1x1": False},
        {"padding1": 2, "stride1": 1, "pool_type": "max", "c1": 6, "c2": 16, "use_1x1": True},
    ]
    for cfg in configs:
        m = init_lazy_and_weights(ConfigurableCNN(**cfg), (1, 1, 28, 28), init_strategy="kaiming")
        assert count_parameters(m) > 0
        out = m(x)
        assert out.shape == (4, 10)

    mlp = init_lazy_and_weights(FashionMLP(), (1, 1, 28, 28), init_strategy="kaiming")
    assert mlp(x).shape == (4, 10)
