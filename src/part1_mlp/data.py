"""Préparation des données tabulaires Adult Income pour la Partie I (MLP).

Garantit l'absence de fuite de données : l'imputation, la standardisation et
l'encodage catégoriel sont ajustés exclusivement sur l'ensemble d'apprentissage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class AdultDataBundle:
    """Regroupe les jeux prétraités, les indices de découpage et les DataLoaders."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    input_dim: int
    feature_names: list[str]
    numeric_cols: list[str]
    categorical_cols: list[str]
    preprocessor: ColumnTransformer
    stats: dict[str, Any]


def _normalize_missing_and_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les chaînes (espaces, '?') et normalise les types catégoriels."""
    cleaned = df.copy()
    for col in cleaned.columns:
        dtype = cleaned[col].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            cleaned[col] = cleaned[col].astype(np.float64)
        else:
            # Conversion en object pour homogénéiser Categorical/String sous pandas 3.x
            series = cleaned[col].astype("object")
            mask_na = series.isna()
            series = series.where(~mask_na, np.nan)
            cleaned_vals = []
            for val in series:
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    cleaned_vals.append(np.nan)
                else:
                    text = str(val).strip()
                    cleaned_vals.append(np.nan if text in {"", "?"} else text)
            cleaned[col] = pd.Series(cleaned_vals, index=cleaned.index, dtype="object")
    return cleaned


def load_adult_raw(
    data_home: str | Path = "data/openml",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Charge le jeu de données Adult Income (version 2) depuis OpenML.

    Returns:
        Tuple ``(X, y)`` où ``X`` est un ``DataFrame`` nettoyé (valeurs manquantes
        en ``np.nan``) et ``y`` un tableau binaire (``0`` pour ``<=50K``, ``1`` pour ``>50K``).
    """
    dataset = fetch_openml(
        name="adult",
        version=2,
        as_frame=True,
        data_home=str(data_home),
    )
    X = _normalize_missing_and_strings(dataset.data)

    raw_y = dataset.target.astype(str).str.strip().str.rstrip(".")
    unknown_labels = set(raw_y.unique()) - {"<=50K", ">50K"}
    if unknown_labels:
        raise ValueError(f"Étiquettes inattendues dans Adult Income : {unknown_labels}")
    y = (raw_y == ">50K").astype(np.int64).to_numpy()
    return X, y


def split_indices_stratified(
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Découpe les indices de manière stratifiée selon les ratios fournis."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"La somme des ratios doit valoir 1.0, obtenu : {total}.")

    all_idx = np.arange(len(y))
    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=temp_ratio,
        stratify=y,
        random_state=seed,
    )

    val_share_in_temp = val_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_share_in_temp,
        stratify=y[temp_idx],
        random_state=seed,
    )
    return (
        np.sort(train_idx),
        np.sort(val_idx),
        np.sort(test_idx),
    )


def build_preprocessor(
    X_train: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Construit le pipeline de prétraitement scikit-learn (non ajusté)."""
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def preprocess_splits(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    ColumnTransformer,
    list[str],
    list[str],
    list[str],
]:
    """Ajuste le prétraitement sur train uniquement, puis transforme les trois splits."""
    X_clean = _normalize_missing_and_strings(X)
    X_train_df = X_clean.iloc[train_idx]
    X_val_df = X_clean.iloc[val_idx]
    X_test_df = X_clean.iloc[test_idx]

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train_df)

    # Ajustement STRICT sur l'ensemble d'apprentissage (aucune fuite de données)
    X_train = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X_val_df), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_df), dtype=np.float32)

    for split_name, arr in (("train", X_train), ("val", X_val), ("test", X_test)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Valeurs NaN ou infinies détectées après prétraitement ({split_name}).")

    feature_names = list(preprocessor.get_feature_names_out())
    return (
        X_train,
        X_val,
        X_test,
        y[train_idx].astype(np.int64),
        y[val_idx].astype(np.int64),
        y[test_idx].astype(np.int64),
        preprocessor,
        feature_names,
        numeric_cols,
        categorical_cols,
    )


def _class_distribution(y: np.ndarray) -> dict[str, Any]:
    counts = {str(int(cls)): int((y == cls).sum()) for cls in np.unique(y)}
    pos_rate = float((y == 1).mean())
    return {"counts": counts, "positive_rate": round(pos_rate, 6), "total": int(len(y))}


def prepare_adult_data(
    batch_size: int = 256,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    data_home: str | Path = "data/openml",
    smoke: bool = False,
    smoke_size: int = 600,
    raw_data: tuple[pd.DataFrame, np.ndarray] | None = None,
) -> AdultDataBundle:
    """Prépare intégralement Adult Income et construit les DataLoaders PyTorch."""
    X_raw, y_raw = raw_data if raw_data is not None else load_adult_raw(data_home=data_home)
    X_raw = _normalize_missing_and_strings(X_raw)

    missing_before = {
        col: int(cnt) for col, cnt in X_raw.isna().sum().items() if int(cnt) > 0
    }

    if smoke and len(y_raw) > smoke_size:
        sub_idx, _ = train_test_split(
            np.arange(len(y_raw)),
            train_size=smoke_size,
            stratify=y_raw,
            random_state=seed,
        )
        sub_idx = np.sort(sub_idx)
        X_raw = X_raw.iloc[sub_idx].reset_index(drop=True)
        y_raw = y_raw[sub_idx]

    train_idx, val_idx, test_idx = split_indices_stratified(
        y_raw,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor,
        feature_names,
        numeric_cols,
        categorical_cols,
    ) = preprocess_splits(X_raw, y_raw, train_idx, val_idx, test_idx)

    # Création des DataLoaders reproductibles
    gen = torch.Generator().manual_seed(seed)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    stats: dict[str, Any] = {
        "smoke": smoke,
        "n_samples_total": int(len(y_raw)),
        "n_features_raw": int(X_raw.shape[1]),
        "n_features_numeric": len(numeric_cols),
        "n_features_categorical": len(categorical_cols),
        "n_features_processed": int(X_train.shape[1]),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "missing_before_imputation": missing_before,
        "missing_after_imputation": 0,
        "splits": {
            "train": _class_distribution(y_train),
            "val": _class_distribution(y_val),
            "test": _class_distribution(y_test),
        },
        "ratios_requested": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
    }

    return AdultDataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        input_dim=int(X_train.shape[1]),
        feature_names=feature_names,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        preprocessor=preprocessor,
        stats=stats,
    )
