"""Architectures MLP, stratégies d'initialisation et inspection des paramètres.

Ce module ne lit ni n'écrit aucun fichier sur disque. Il reprend les notations
et conventions de la fiche de synthèse « MLP et PyTorch ».
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def build_mlp_sequential(
    input_dim: int,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    num_classes: int = 2,
) -> nn.Sequential:
    """Construit un MLP avec ``nn.Sequential``.

    Architecture par défaut : ``d -> 128 -> ReLU -> Dropout -> 64 -> ReLU -> Dropout -> 2``.
    """
    layers: list[nn.Module] = []
    prev_dim = input_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, num_classes))
    return nn.Sequential(*layers)


class MLP(nn.Module):
    """MLP implémenté comme sous-classe personnalisée de ``nn.Module``.

    Utilise ``nn.ModuleList`` (et non une simple liste Python) pour garantir
    l'enregistrement correct de tous les paramètres dans ``parameters()`` et
    ``state_dict()``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        prev_dim = input_dim
        for h_dim in hidden_dims:
            self.hidden_layers.append(nn.Linear(prev_dim, h_dim))
            prev_dim = h_dim
        self.output = nn.Linear(prev_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propagation avant : couches cachées linéaires + ReLU + Dropout, puis logits."""
        h = x
        for layer in self.hidden_layers:
            h = self.dropout(self.act(layer(h)))
        return self.output(h)


def build_mlp(
    architecture: str,
    input_dim: int,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    num_classes: int = 2,
) -> nn.Module:
    """Fabrique un MLP selon la variante choisie (``"sequential"`` ou ``"custom"``)."""
    arch = architecture.lower()
    if arch == "sequential":
        return build_mlp_sequential(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            num_classes=num_classes,
        )
    if arch == "custom":
        return MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            num_classes=num_classes,
        )
    raise ValueError(f"Variante MLP non reconnue : {architecture!r}.")


def copy_linear_weights(source: nn.Module, target: nn.Module) -> None:
    """Copie les poids et biais des couches ``nn.Linear`` dans l'ordre d'apparition.

    Permet de vérifier rigoureusement que ``nn.Sequential`` et la classe ``MLP``
    produisent exactement les mêmes sorties à poids identiques.
    """
    src_linears = [m for m in source.modules() if isinstance(m, nn.Linear)]
    tgt_linears = [m for m in target.modules() if isinstance(m, nn.Linear)]
    if len(src_linears) != len(tgt_linears):
        raise ValueError(
            f"Nombre de couches linéaires différent : {len(src_linears)} vs {len(tgt_linears)}."
        )
    with torch.no_grad():
        for src, tgt in zip(src_linears, tgt_linears):
            tgt.weight.copy_(src.weight)
            if src.bias is not None and tgt.bias is not None:
                tgt.bias.copy_(src.bias)


def init_normal(module: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    """Initialisation gaussienne des poids et mise à zéro des biais."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=mean, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_constant(module: nn.Module, value: float = 1.0) -> None:
    """Initialisation constante des poids (utile pour illustrer la symétrie)."""
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, value)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_xavier(module: nn.Module) -> None:
    """Initialisation uniforme de Xavier et mise à zéro des biais."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def apply_initialization(
    model: nn.Module,
    strategy: str = "xavier",
    normal_mean: float = 0.0,
    normal_std: float = 0.01,
    constant_value: float = 1.0,
) -> nn.Module:
    """Applique une stratégie d'initialisation à toutes les couches linéaires."""
    strat = strategy.lower()
    if strat == "normal":
        model.apply(lambda m: init_normal(m, mean=normal_mean, std=normal_std))
    elif strat == "constant":
        model.apply(lambda m: init_constant(m, value=constant_value))
    elif strat == "xavier":
        model.apply(init_xavier)
    else:
        raise ValueError(f"Stratégie d'initialisation non reconnue : {strategy!r}.")
    return model


def inspect_model_parameters(model: nn.Module) -> dict[str, Any]:
    """Inspecte ``named_parameters()`` et ``state_dict()`` d'un modèle PyTorch."""
    named_info: list[dict[str, Any]] = []
    for name, param in model.named_parameters():
        data = param.detach().float()
        named_info.append(
            {
                "name": name,
                "shape": list(param.shape),
                "numel": int(param.numel()),
                "dtype": str(param.dtype),
                "device": str(param.device),
                "requires_grad": bool(param.requires_grad),
                "mean": float(data.mean().item()),
                "std": float(data.std(unbiased=False).item()),
                "min": float(data.min().item()),
                "max": float(data.max().item()),
                "has_grad": param.grad is not None,
            }
        )

    state_keys = [
        {"key": k, "shape": list(v.shape), "dtype": str(v.dtype)}
        for k, v in model.state_dict().items()
    ]
    total_params = sum(item["numel"] for item in named_info)
    return {
        "total_parameters": total_params,
        "named_parameters": named_info,
        "state_dict_entries": state_keys,
    }


def diagnose_symmetry(
    input_dim: int,
    strategy: str,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    hidden_dims: tuple[int, ...] = (128, 64),
    normal_std: float = 0.01,
    constant_value: float = 1.0,
) -> dict[str, float]:
    """Mesure l'identicité des neurones cachés et de leurs gradients après 1 pas.

    Le dropout est désactivé (``dropout=0.0``) afin d'observer la symétrie pure
    induite par l'initialisation, sans rupture artificielle due aux masques aléatoires.
    """
    model = MLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=0.0, num_classes=2)
    apply_initialization(
        model,
        strategy=strategy,
        normal_std=normal_std,
        constant_value=constant_value,
    )
    model.zero_grad()
    logits = model(x_batch)
    loss = nn.functional.cross_entropy(logits, y_batch)
    loss.backward()

    first_layer = model.hidden_layers[0]
    w = first_layer.weight.detach()
    g = first_layer.weight.grad.detach()
    w_row_diff = float((w - w[0:1]).abs().max().item())
    g_row_diff = float((g - g[0:1]).abs().max().item())

    return {
        "strategy": strategy,
        "loss_step0": float(loss.detach().item()),
        "weight_max_row_diff": w_row_diff,
        "grad_max_row_diff": g_row_diff,
        "grad_norm_fc1": float(g.norm(2).item()),
    }
