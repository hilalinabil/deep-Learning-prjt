"""Architectures CNN (LeNet baseline, variante améliorée/ablation) et MLP image.

Ce module ne lit ni n'écrit aucun fichier. Pour les couches ``Lazy*``, un passage
avant factice est systématiquement exécuté avant l'initialisation ou le comptage
des paramètres.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _make_activation(name: str) -> nn.Module:
    act = name.lower()
    if act == "sigmoid":
        return nn.Sigmoid()
    if act == "relu":
        return nn.ReLU()
    raise ValueError(f"Activation non reconnue : {name!r}.")


def _make_pool(pool_type: str, kernel_size: int = 2, stride: int = 2) -> nn.Module:
    pt = pool_type.lower()
    if pt == "avg":
        return nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
    if pt == "max":
        return nn.MaxPool2d(kernel_size=kernel_size, stride=stride)
    raise ValueError(f"Type de pooling non reconnu : {pool_type!r}.")


class LeNet(nn.Module):
    """Architecture LeNet classique conforme à la fiche de synthèse CNN.

    Chaîne dimensionnelle pour entrée ``(1, 28, 28)`` :
    ``6x28x28 -> 6x14x14 -> 16x10x10 -> 16x5x5 -> 400 -> 120 -> 84 -> 10``.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyConv2d(6, kernel_size=5, padding=2),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120),
            nn.Sigmoid(),
            nn.LazyLinear(84),
            nn.Sigmoid(),
            nn.LazyLinear(num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConfigurableCNN(nn.Module):
    """Variante améliorée et paramétrable de LeNet pour les études d'ablation.

    Permet de faire varier un seul facteur à la fois : padding, stride, type de
    pooling, nombre de filtres et présence d'une convolution 1x1.
    """

    def __init__(
        self,
        num_classes: int = 10,
        c1: int = 6,
        c2: int = 16,
        padding1: int = 2,
        padding2: int = 0,
        stride1: int = 1,
        stride2: int = 1,
        pool_type: str = "max",
        activation: str = "relu",
        use_1x1: bool = False,
        c1x1: int | None = None,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.LazyConv2d(c1, kernel_size=5, padding=padding1, stride=stride1),
            _make_activation(activation),
            _make_pool(pool_type, kernel_size=2, stride=2),
            nn.LazyConv2d(c2, kernel_size=5, padding=padding2, stride=stride2),
            _make_activation(activation),
        ]
        if use_1x1:
            out_1x1 = c2 if c1x1 is None else c1x1
            layers.append(nn.LazyConv2d(out_1x1, kernel_size=1))
            layers.append(_make_activation(activation))
        layers.extend(
            [
                _make_pool(pool_type, kernel_size=2, stride=2),
                nn.Flatten(),
                nn.LazyLinear(120),
                _make_activation(activation),
                nn.LazyLinear(84),
                _make_activation(activation),
                nn.LazyLinear(num_classes),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FashionMLP(nn.Module):
    """Perceptron multicouche simple sur images aplaties (référence de comparaison)."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        for h_dim in hidden_dims:
            layers.append(nn.LazyLinear(h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
        layers.append(nn.LazyLinear(num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def init_lazy_and_weights(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 1, 28, 28),
    init_strategy: str = "xavier",
) -> nn.Module:
    """Matérialise les couches ``Lazy*`` par un passage factice puis initialise les poids."""
    dummy = torch.zeros(input_shape)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        _ = model(dummy)
    model.train(was_training)

    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            if init_strategy == "xavier":
                nn.init.xavier_uniform_(module.weight)
            elif init_strategy == "kaiming":
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            else:
                raise ValueError(f"Initialisation non reconnue : {init_strategy!r}.")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    model.apply(_init)
    return model


def build_part2_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instancie et matérialise un modèle de la Partie II depuis une config YAML."""
    kind = model_cfg["type"].lower()
    num_classes = int(model_cfg.get("num_classes", 10))
    init_strategy = model_cfg.get("init_strategy", "xavier")

    if kind == "lenet":
        model: nn.Module = LeNet(num_classes=num_classes)
    elif kind == "cnn":
        model = ConfigurableCNN(
            num_classes=num_classes,
            c1=int(model_cfg.get("c1", 6)),
            c2=int(model_cfg.get("c2", 16)),
            padding1=int(model_cfg.get("padding1", 2)),
            padding2=int(model_cfg.get("padding2", 0)),
            stride1=int(model_cfg.get("stride1", 1)),
            stride2=int(model_cfg.get("stride2", 1)),
            pool_type=model_cfg.get("pool_type", "max"),
            activation=model_cfg.get("activation", "relu"),
            use_1x1=bool(model_cfg.get("use_1x1", False)),
            c1x1=model_cfg.get("c1x1"),
        )
    elif kind == "mlp":
        hidden_dims = tuple(int(h) for h in model_cfg.get("hidden_dims", [256, 128]))
        model = FashionMLP(
            hidden_dims=hidden_dims,
            dropout=float(model_cfg.get("dropout", 0.2)),
            num_classes=num_classes,
        )
    else:
        raise ValueError(f"Type de modèle Partie II inconnu : {kind!r}.")

    return init_lazy_and_weights(model, input_shape=(1, 1, 28, 28), init_strategy=init_strategy)


def trace_layer_shapes(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 1, 28, 28),
) -> list[dict[str, Any]]:
    """Enregistre la dimension de sortie après chaque sous-couche de ``model.net``."""
    x = torch.randn(input_shape)
    rows: list[dict[str, Any]] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for idx, layer in enumerate(model.net):
            x = layer(x)
            rows.append(
                {
                    "index": idx,
                    "layer": layer.__class__.__name__,
                    "output_shape": list(x.shape),
                }
            )
    model.train(was_training)
    return rows


def extract_conv_feature_maps(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> list[tuple[str, torch.Tensor]]:
    """Extrait les cartes de caractéristiques après chaque couche ``nn.Conv2d``."""
    was_training = model.training
    model.eval()
    x = images.to(device)
    maps: list[tuple[str, torch.Tensor]] = []
    conv_idx = 0
    with torch.no_grad():
        for layer in model.net:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                conv_idx += 1
                maps.append((f"Conv{conv_idx} ({layer.out_channels} filtres)", x.detach().cpu()))
    model.train(was_training)
    return maps
