"""Tính chỉ số và vẽ confusion matrix (mục 6 của notebook)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def per_class_metrics(model_name: str, y_true, y_pred, labels) -> list[dict]:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return [
        {
            "Mô hình": model_name,
            "Nhóm nhãn": label,
            "Precision": report[label]["precision"],
            "Recall": report[label]["recall"],
            "F1-score": report[label]["f1-score"],
            "Support": int(report[label]["support"]),
        }
        for label in labels
    ]


def summary_metrics(model_name: str, y_true, y_pred) -> dict:
    return {
        "Mô hình": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(y_true, y_pred, average="macro"),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted"),
    }


def plot_confusion_matrix(y_true, y_pred, labels, title: str, out_path: Path | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def to_frame(rows: list[dict], sort_by: str | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if sort_by:
        df = df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    return df
