"""Chạy toàn bộ pipeline ngoài notebook: nạp dữ liệu → tiền xử lý → huấn luyện → đánh giá.

Ví dụ:
    python scripts/train.py
    python scripts/train.py --data-dir D:/datasets/MachineLearningCSV --max-rows-per-class 10000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids import config  # noqa: E402
from nids.data import load_sampled_dataset  # noqa: E402
from nids.evaluation import (  # noqa: E402
    per_class_metrics,
    plot_confusion_matrix,
    summary_metrics,
    to_frame,
)
from nids.models import build_baseline, build_models  # noqa: E402
from nids.preprocessing import clean_dataset, split_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--max-rows-per-class", type=int, default=config.MAX_ROWS_PER_CLASS,
                   help="Giới hạn số flow mỗi nhóm; bỏ trống để dùng toàn bộ dữ liệu")
    p.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    metrics_dir = args.results_dir / "metrics"
    figures_dir = args.results_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    # 1) Nạp dữ liệu
    df, raw_counts = load_sampled_dataset(
        args.data_dir, args.chunk_size, args.max_rows_per_class, args.seed
    )
    raw_counts.to_csv(metrics_dir / "raw_label_distribution.csv", index=False)
    print(f"\nDữ liệu đưa vào mô hình: {len(df):,} dòng")

    # 2) Tiền xử lý + chia tập
    X, y = clean_dataset(df)
    s = split_dataset(X, y, args.seed)
    labels = sorted(y.unique())
    print(f"Sau làm sạch: {X.shape}; train/val/test = "
          f"{len(s.y_train):,}/{len(s.y_val):,}/{len(s.y_test):,}")

    # 3) Huấn luyện + so sánh trên validation
    models = build_models(args.seed)
    val_rows, val_summary = [], []
    for name, model in models.items():
        start = time.time()
        model.fit(s.X_train, s.y_train)
        elapsed = time.time() - start
        pred = model.predict(s.X_val)
        val_rows += per_class_metrics(name, s.y_val, pred, labels)
        val_summary.append({**summary_metrics(name, s.y_val, pred), "Thời gian train (giây)": elapsed})
        print(f"{name}: train {elapsed:.1f}s")

    baseline = build_baseline().fit(s.X_train, s.y_train)
    val_summary.append(summary_metrics("Dummy (most frequent)", s.y_val, baseline.predict(s.X_val)))

    val_per_class = to_frame(val_rows)
    val_summary_df = to_frame(val_summary, sort_by="Macro F1")
    best_name = val_summary_df.loc[val_summary_df["Mô hình"].isin(models), "Mô hình"].iloc[0]
    print("\nValidation:\n", val_summary_df.round(4).to_string(index=False))
    print("Mô hình được chọn theo validation macro F1:", best_name)

    # 4) Fit lại trên train + val, đánh giá một lần trên test
    X_tv = pd.concat([s.X_train, s.X_val])
    y_tv = pd.concat([s.y_train, s.y_val])
    test_rows, test_summary, final_models = [], [], {}
    for name, model in models.items():
        final = clone(model).fit(X_tv, y_tv)
        pred = final.predict(s.X_test)
        final_models[name] = final
        test_rows += per_class_metrics(name, s.y_test, pred, labels)
        test_summary.append(summary_metrics(name, s.y_test, pred))
        safe = name.lower().replace(" ", "_")
        plot_confusion_matrix(s.y_test, pred, labels, f"Confusion Matrix (normalized) — {name}",
                              figures_dir / f"confusion_matrix_{safe}.png")

    test_per_class = to_frame(test_rows)
    test_summary_df = to_frame(test_summary, sort_by="Macro F1")
    print("\nTest (chỉ báo cáo, không dùng để chọn mô hình):\n",
          test_summary_df.round(4).to_string(index=False))
    print("\nTest theo từng lớp:\n", test_per_class.round(4).to_string(index=False))

    # 5) Lưu kết quả
    val_per_class.to_csv(metrics_dir / "validation_metrics_per_class.csv", index=False)
    val_summary_df.to_csv(metrics_dir / "validation_model_comparison.csv", index=False)
    test_per_class.to_csv(metrics_dir / "test_metrics_both_models_per_class.csv", index=False)
    test_summary_df.to_csv(metrics_dir / "test_model_comparison.csv", index=False)
    dump(final_models[best_name], args.models_dir / "cicids2017_intrusion_detector.joblib")
    print(f"\nĐã lưu metric vào {metrics_dir}, hình vào {figures_dir}, mô hình vào {args.models_dir}")


if __name__ == "__main__":
    main()
