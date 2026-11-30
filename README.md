# NT120 — Network Intrusion Detection from Flow-Based Features using Machine Learning

**Phát hiện xâm nhập mạng từ đặc trưng luồng bằng học máy có giám sát**

Đồ án môn học **NT120 — Nhập môn Trí tuệ nhân tạo cho Mạng máy tính và An toàn thông tin**, Nhóm 8.

| MSSV | Họ và tên | Phụ trách chính |
|---|---|---|
| 24520862 | Nguyễn Đình Anh Khôi | Chuẩn bị dữ liệu, EDA, HistGradientBoosting, Dummy baseline |
| 24520871 | Trần Minh Khôi | Tiền xử lý, chia tập, xử lý mất cân bằng, Random Forest |

## Tổng quan

Phân loại đa lớp các luồng mạng (flow) trong bộ dữ liệu [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) thành 6 nhóm:
`BENIGN`, `DoS/DDoS`, `Brute Force`, `Web Attack`, `Infiltration`, `Other Attack`.

- **Đầu vào:** khoảng 78 đặc trưng số của flow do CICFlowMeter trích xuất (thời lượng, số gói, số byte, tốc độ, inter-arrival time…).
- **Mô hình:** Random Forest và HistGradientBoosting (scikit-learn), so với baseline `DummyClassifier`.
- **Tiêu chí chọn mô hình:** macro F1 trên tập validation; test chỉ dùng để báo cáo cuối.

```text
CSV (chunk) → đếm nhãn gốc → lấy mẫu ≤ 20.000 flow/nhóm → EDA
  → ánh xạ 6 nhóm nhãn + loại metadata + xử lý Inf/NaN/duplicate
  → chia phân tầng 70/15/15
  → Pipeline(Median Imputer → Classifier), class weight cho mất cân bằng
  → so sánh macro F1 trên validation → fit lại train+val → đánh giá test
```

## Cấu trúc repo

```text
NT120-Network-Intrusion-Detection-ML/
├── notebooks/
│   └── NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb   # Notebook báo cáo chính (13 mục, chạy trên Colab)
├── src/nids/                  # Code pipeline tách module, dùng lại được
│   ├── config.py              # Seed, đường dẫn, siêu tham số chia tập
│   ├── data.py                # Đọc CSV theo chunk, ánh xạ nhãn, lấy mẫu
│   ├── preprocessing.py       # Làm sạch, chia train/val/test
│   ├── models.py              # Random Forest, HistGradientBoosting, Dummy
│   └── evaluation.py          # Metric theo lớp, confusion matrix
├── scripts/
│   └── train.py               # Chạy toàn bộ pipeline từ dòng lệnh
├── data/
│   ├── README.md              # Hướng dẫn tải CIC-IDS2017
│   └── raw/                   # Đặt CSV tại đây (bị .gitignore)
├── results/
│   ├── figures/               # Confusion matrix, biểu đồ
│   └── metrics/               # Bảng metric CSV
├── models/                    # Mô hình .joblib (bị .gitignore)
├── docs/                      # Báo cáo, slide
├── requirements.txt
└── README.md
```

## Cách chạy

### Cách 1 — Google Colab (khuyến nghị để chấm bài)

1. Tải `MachineLearningCSV.zip` và đặt các CSV vào `MyDrive/NT120/CICIDS2017/MachineLearningCSV` (chi tiết ở [data/README.md](data/README.md)).
2. Mở [notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb) bằng Colab → **Runtime → Run all**.

### Cách 2 — Chạy cục bộ

```bash
git clone https://github.com/Ndakoii/NT120-Network-Intrusion-Detection-ML.git
cd NT120-Network-Intrusion-Detection-ML
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Giải nén CSV vào `data/raw/MachineLearningCSV/`, sau đó:

```bash
# Chạy notebook
jupyter notebook notebooks/

# Hoặc chạy pipeline bằng script (kết quả ghi vào results/ và models/)
python scripts/train.py
python scripts/train.py --max-rows-per-class 10000   # chạy nhanh hơn
```

## Kết quả

Kết quả thực nghiệm (bảng precision/recall/F1 theo từng lớp, confusion matrix) được tạo khi chạy notebook hoặc `scripts/train.py` và lưu trong `results/`. Nhóm cập nhật bảng tóm tắt tại đây sau khi chạy trên dữ liệu CIC-IDS2017 thật.

| Mô hình | Accuracy | Macro F1 (val) | Macro F1 (test) |
|---|---|---|---|
| Random Forest | — | — | — |
| HistGradientBoosting | — | — | — |
| Dummy (most frequent) | — | — | — |

## Hạn chế

- Lấy mẫu tối đa 20.000 flow mỗi nhóm để vừa RAM Colab → metric phản ánh mẫu thực nghiệm, không phải toàn bộ ~2,8 triệu flow.
- Nhãn chi tiết được gom thành 6 nhóm; nhóm `Infiltration` rất ít mẫu (36 flow gốc) nên chỉ số dao động mạnh.
- CIC-IDS2017 là benchmark trong môi trường cố định; chưa kiểm chứng trên dữ liệu khác (CIC-IDS2018…).

## Tài liệu tham khảo

1. Canadian Institute for Cybersecurity, *Intrusion Detection Evaluation Dataset (CIC-IDS2017)*. <https://www.unb.ca/cic/datasets/ids-2017.html>
2. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *ICISSP*, 2018.
3. L. Breiman, “Random Forests,” *Machine Learning*, 45, 5–32, 2001.
4. scikit-learn: [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
