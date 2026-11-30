"""Làm sạch dữ liệu và chia train/validation/test (mục 4 của notebook)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import METADATA_COLUMNS, MIN_SAMPLES_PER_CLASS, SEED, TEST_VAL_SIZE, VAL_TEST_RATIO
from .data import find_label_column, map_attack_label


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Ánh xạ nhãn, loại metadata, chuyển về số, xử lý Inf/NaN và bản ghi trùng."""
    clean_df = df.copy()
    clean_df.columns = [str(c).strip() for c in clean_df.columns]
    clean_df = clean_df.loc[:, ~clean_df.columns.duplicated()].copy()
    label_col = find_label_column(clean_df.columns)

    raw_y = clean_df[label_col].astype("string").str.strip()
    valid = raw_y.notna() & raw_y.ne("")
    clean_df = clean_df.loc[valid]
    y_all = raw_y[valid].map(map_attack_label).astype(str)

    drop_cols = [label_col] + [
        c for c in clean_df.columns
        if c != label_col and (
            c.strip().lower() in METADATA_COLUMNS or c.strip().lower().startswith("unnamed:")
        )
    ]
    X_all = clean_df.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")
    X_all = X_all.replace([np.inf, -np.inf], np.nan)
    X_all = X_all.drop(columns=X_all.columns[X_all.isna().all()])

    valid_rows = X_all.notna().any(axis=1)
    X_all, y_all = X_all.loc[valid_rows], y_all.loc[valid_rows]

    combined = X_all.copy()
    combined["attack_category"] = y_all
    combined = combined.drop_duplicates().reset_index(drop=True)
    return combined.drop(columns=["attack_category"]), combined["attack_category"]


@dataclass
class Splits:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def split_dataset(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> Splits:
    """Chia phân tầng 70/15/15."""
    counts = y.value_counts()
    if counts.min() < MIN_SAMPLES_PER_CLASS:
        raise ValueError(f"Có nhóm nhãn dưới {MIN_SAMPLES_PER_CLASS} mẫu:\n{counts}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=TEST_VAL_SIZE, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=VAL_TEST_RATIO, random_state=seed, stratify=y_temp
    )
    return Splits(X_train, y_train, X_val, y_val, X_test, y_test)
