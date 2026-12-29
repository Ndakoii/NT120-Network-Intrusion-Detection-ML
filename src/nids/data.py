"""Nạp CIC-IDS2017 theo chunk, đếm nhãn gốc, giữ toàn bộ flow hoặc lấy mẫu theo nhóm (tùy chọn)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CHUNK_SIZE, MAX_ROWS_PER_CLASS, SEED


def map_attack_label(raw_label) -> str:
    """Gom nhãn gốc CIC-IDS2017 về 6 nhóm dùng cho bài toán phân loại."""
    label = str(raw_label).strip().lower()
    label = label.replace("–", "-").replace("—", "-")

    if label == "benign":
        return "BENIGN"
    if "infiltration" in label:
        return "Infiltration"
    if "web attack" in label:
        return "Web Attack"
    if "patator" in label or "brute force" in label:
        return "Brute Force"
    if "dos" in label or "ddos" in label:
        return "DoS/DDoS"
    return "Other Attack"


def find_label_column(columns) -> str:
    for col in columns:
        if str(col).strip().lower() == "label":
            return col
    raise KeyError("Không tìm thấy cột Label.")


def list_csv_files(data_dir: Path) -> list[Path]:
    files = sorted(Path(data_dir).rglob("*.csv")) if Path(data_dir).exists() else []
    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy CSV trong {data_dir}. Hãy giải nén MachineLearningCSV.zip "
            "vào data/raw/MachineLearningCSV (xem data/README.md)."
        )
    return files


def load_sampled_dataset(
    data_dir: Path,
    chunk_size: int = CHUNK_SIZE,
    max_rows_per_class: int | None = MAX_ROWS_PER_CLASS,
    seed: int = SEED,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc toàn bộ CSV theo chunk.

    Trả về:
        df: toàn bộ flow nếu ``max_rows_per_class`` là None; ngược lại là mẫu tối đa
            chừng đó dòng cho mỗi nhóm nhãn (random-priority sampling). Giữ nguyên cột gốc.
        raw_label_counts_df: phân bố nhãn gốc trên TOÀN BỘ CSV (trước khi lấy mẫu).
    """
    rng = np.random.default_rng(seed)
    raw_label_counts: Counter = Counter()
    reservoirs: dict[str, pd.DataFrame] = {}

    for csv_path in list_csv_files(data_dir):
        if verbose:
            print(f"Đang đọc: {csv_path.name}")
        reader = pd.read_csv(
            csv_path,
            chunksize=chunk_size,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace",
        )
        for chunk in reader:
            chunk.columns = [str(c).replace("﻿", "").strip() for c in chunk.columns]
            chunk = chunk.loc[:, ~chunk.columns.duplicated()].copy()
            label_col = find_label_column(chunk.columns)

            raw_labels = chunk[label_col].astype("string").str.strip()
            valid = raw_labels.notna() & raw_labels.ne("")
            raw_label_counts.update(raw_labels[valid].astype(str).tolist())
            if not valid.any():
                continue

            valid_chunk = chunk.loc[valid].copy()
            valid_chunk["__category"] = raw_labels[valid].map(map_attack_label).to_numpy()

            for category, group in valid_chunk.groupby("__category", sort=False):
                group = group.copy()
                if max_rows_per_class is not None:
                    group["__priority"] = rng.random(len(group))
                previous = reservoirs.get(category)
                if previous is not None:
                    group = pd.concat([previous, group], ignore_index=True, sort=False)
                if max_rows_per_class is not None and len(group) > max_rows_per_class:
                    group = group.nsmallest(max_rows_per_class, "__priority")
                reservoirs[category] = group

    if not raw_label_counts or not reservoirs:
        raise ValueError("Không đọc được nhãn hợp lệ từ các CSV.")

    counts_df = (
        pd.DataFrame(raw_label_counts.items(), columns=["Nhãn gốc", "Số flow"])
        .sort_values("Số flow", ascending=False)
        .reset_index(drop=True)
    )
    counts_df["Tỷ lệ (%)"] = counts_df["Số flow"] / counts_df["Số flow"].sum() * 100

    df = pd.concat(reservoirs.values(), ignore_index=True, sort=False)
    df = df.drop(columns=["__category", "__priority"], errors="ignore")
    return df, counts_df
