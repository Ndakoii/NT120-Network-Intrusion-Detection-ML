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

- **Đầu vào:** 78 đặc trưng số của flow do CICFlowMeter trích xuất (thời lượng, số gói, số byte, tốc độ, inter-arrival time…).
- **Mô hình:** Random Forest và HistGradientBoosting (scikit-learn), so với baseline `DummyClassifier`.
- **Tiêu chí chọn mô hình:** macro F1 trên tập validation; tập test chỉ dùng một lần để báo cáo cuối.

```text
8 file CSV (đọc theo chunk) → đếm nhãn gốc + thống kê chất lượng trên toàn bộ 2,83 triệu flow
  → lấy mẫu ≤ 20.000 flow / nhóm (seed 42) → EDA
  → ánh xạ 6 nhóm nhãn + xử lý Inf/NaN + loại bản ghi trùng
  → chia phân tầng 70 / 15 / 15
  → Pipeline(Median Imputer → Classifier), trọng số lớp cho mất cân bằng
  → so sánh macro F1 trên validation → fit lại trên train + val → đánh giá test
```

## Cấu trúc repo

```text
NT120-Network-Intrusion-Detection-ML/
├── notebooks/
│   ├── NT120_DoAn_Nhom8_NetworkIntrusionDetection_Colab.ipynb   # ★ Bản đã chạy trên Google Colab, có đủ output (dùng để báo cáo)
│   ├── NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb         # Bản nguồn của notebook báo cáo (13 mục, không kèm output)
│   ├── 01_Dataset_EDA.ipynb           # Mục 3   : kiểm tra dataset, EDA            → lưu mẫu df
│   ├── 02_Preprocessing.ipynb         # Mục 4   : làm sạch, chia tập               → lưu results/splits/
│   ├── 03_HistGradientBoosting.ipynb  # Mục 5.3.2: huấn luyện HGB                  → lưu mô hình
│   ├── 04_RandomForest.ipynb          # Mục 5.3.1: huấn luyện RF                   → lưu mô hình
│   └── 05_Model_Comparison.ipynb      # Mục 5.2, 5.4, 6, 7, 11: so sánh, đánh giá test
├── src/nids/                  # Code pipeline tách module (cùng logic với notebook)
│   ├── config.py              # Seed, đường dẫn, tham số chia tập
│   ├── data.py                # Đọc CSV theo chunk, ánh xạ nhãn, lấy mẫu
│   ├── preprocessing.py       # Làm sạch, chia train/val/test
│   ├── models.py              # Random Forest, HistGradientBoosting, Dummy
│   └── evaluation.py          # Metric theo lớp, confusion matrix
├── scripts/
│   └── train.py               # Chạy toàn bộ pipeline từ dòng lệnh
├── data/
│   ├── README.md              # Hướng dẫn tải CIC-IDS2017, bảng ánh xạ nhãn
│   └── raw/                   # Đặt CSV tại đây (không đưa lên Git)
├── results/
│   ├── figures/               # Biểu đồ EDA (eda_*.png)
│   ├── metrics/               # Bảng EDA (eda_*.csv) và bảng metric validation/test
│   └── splits/                # Dữ liệu bàn giao giữa notebook 02 → 05 (tạo khi chạy, không đưa lên Git)
├── models/                    # Mô hình .joblib (tạo khi chạy, không đưa lên Git)
├── docs/                      # Báo cáo, slide
├── requirements.txt
└── README.md
```

**Notebook dùng để báo cáo** là [`NT120_DoAn_Nhom8_NetworkIntrusionDetection_Colab.ipynb`](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection_Colab.ipynb): đủ 13 mục theo mẫu của giảng viên, đã *Run all* trên Google Colab và lưu kèm toàn bộ bảng, biểu đồ.
`NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb` là bản nguồn không kèm output.
Các notebook `01`–`05` là notebook làm việc theo phân công, code được tách nguyên văn từ bản chính và cho kết quả giống hệt.

## Cách chạy

### Cách 1 — Google Colab (khuyến nghị)

1. Tải `MachineLearningCSV.zip` từ [trang CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), giải nén và tải 8 file CSV lên
   `MyDrive/NT120/CICIDS2017/MachineLearningCSV/` (chi tiết ở [data/README.md](data/README.md)).
2. Mở [notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb) bằng Colab
   → **Runtime → Run all** → cấp quyền Google Drive khi được hỏi. Toàn bộ notebook chạy trong vài phút trên CPU, không cần GPU.

**Chạy các notebook làm việc** (tùy chọn): mỗi notebook *Run all* theo thứ tự dưới đây; dữ liệu được bàn giao qua `MyDrive/NT120/results/`.

| Thứ tự | Notebook | Cần chạy trước |
|---|---|---|
| 1 | `01_Dataset_EDA` | — |
| 2 | `02_Preprocessing` | 01 |
| 3 | `03_HistGradientBoosting` và `04_RandomForest` (thứ tự tùy ý) | 02 |
| 4 | `05_Model_Comparison` | 02, 03, 04 |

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
# Chạy notebook (notebook tự nhận biết môi trường và đọc mọi CSV trong data/raw/)
jupyter notebook notebooks/

# Hoặc chạy pipeline bằng script (kết quả ghi vào results/ và models/)
python scripts/train.py
python scripts/train.py --data-dir data/raw              # nếu CSV nằm thẳng trong data/raw/
python scripts/train.py --max-rows-per-class 10000       # chạy nhanh hơn
```

## Kết quả

### Khám phá dữ liệu (toàn bộ 2.830.743 flow)

- 15 nhãn gốc, `BENIGN` chiếm **80,30%**; nhãn hiếm nhất là `Heartbleed` (11 flow), `Web Attack – Sql Injection` (21) và `Infiltration` (36).
- Mỗi loại tấn công chỉ xuất hiện trong **một** file (một phiên ghi).
- **10,89%** bản ghi trùng lặp hoàn toàn; 698 vector đặc trưng xuất hiện với nhiều hơn một nhãn.
- Inf/NaN chỉ có ở `Flow Bytes/s` và `Flow Packets/s`, đều do `Flow Duration = 0`; 8 cột luôn bằng 0; 5 cặp cột trùng nội dung.

| Phân bố nhãn gốc | Số flow theo file và nhãn |
|---|---|
| ![Phân bố nhãn gốc](results/figures/eda_raw_label_distribution.png) | ![Nhãn theo file](results/figures/eda_labels_by_file.png) |

### Mô hình

Mẫu 66.306 flow sau làm sạch; validation và test mỗi tập 9.946 flow (seed 42).

**Chạy trên Google Colab** (scikit-learn 1.6.1, NumPy 2.4.6, Pandas 2.2.3) — kết quả dùng để báo cáo:

| Mô hình | Macro F1 (val) | Accuracy (val) | Macro F1 (test) | Accuracy (test) |
|---|---|---|---|---|
| **HistGradientBoosting** (được chọn) | **0,9836** | 0,9983 | **0,9840** | 0,9986 |
| Random Forest | 0,9828 | 0,9977 | 0,9553 | 0,9969 |
| Dummy (most frequent) | 0,0766 | 0,2984 | — | — |

**Chạy cục bộ để đối chiếu** (scikit-learn 1.9.1) — các bảng trong `results/metrics/` thuộc lần chạy này. Hai lần chạy dùng cùng dữ liệu, seed và cách chia tập;
chỉ số lệch tối đa khoảng 0,0002 và cùng chọn HistGradientBoosting.

| Mô hình | Macro F1 (val) | Accuracy (val) | Macro F1 (test) | Accuracy (test) |
|---|---|---|---|---|
| **HistGradientBoosting** (được chọn) | **0,9838** | 0,9985 | **0,9839** | 0,9984 |
| Random Forest | 0,9828 | 0,9977 | 0,9552 | 0,9968 |
| Dummy (most frequent) | 0,0766 | 0,2984 | — | — |

Kết quả theo từng nhóm của HistGradientBoosting trên test (lần chạy cục bộ):

| Nhóm | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BENIGN | 0,9993 | 0,9960 | 0,9976 | 2.967 |
| Brute Force | 1,0000 | 1,0000 | 1,0000 | 1.373 |
| DoS/DDoS | 0,9969 | 1,0000 | 0,9985 | 2.599 |
| Infiltration | 0,8333 | 1,0000 | 0,9091 | 5 |
| Other Attack | 0,9981 | 0,9985 | 0,9983 | 2.681 |
| Web Attack | 1,0000 | 1,0000 | 1,0000 | 321 |

- Chênh lệch giữa hai mô hình chủ yếu nằm ở lớp hiếm `Infiltration`: Random Forest phát hiện 3/5 flow, HistGradientBoosting phát hiện 5/5.
- Kiểm tra overfitting: macro F1 train 0,9995 so với validation 0,9836 trên Colab (chênh lệch 0,0158); chạy cục bộ là 0,9838 (0,0157).

Bảng đầy đủ nằm trong `results/metrics/` và mục 6–7 của notebook báo cáo.

## Hạn chế

- Lấy mẫu tối đa 20.000 flow mỗi nhóm để vừa RAM Colab → metric phản ánh mẫu thực nghiệm, không phải toàn bộ ~2,8 triệu flow;
  trong nhóm `Other Attack`, `PortScan` lấn át nên mẫu chỉ còn 231 / 1.966 flow `Bot` và 1 / 11 flow `Heartbleed`.
- `Infiltration` chỉ có 36 flow (5 flow trên test) nên chỉ số của lớp này dao động mạnh.
- Phần lớn nhóm tấn công gắn với đúng một cổng đích (DoS/DDoS, Web Attack → 80; FTP → 21; SSH → 22); giữ `Destination Port` có thể khiến mô hình học theo kịch bản ghi thay vì hành vi luồng.
- CIC-IDS2017 là benchmark trong môi trường cố định; chưa kiểm chứng trên dữ liệu khác (CIC-IDS2018…), chưa dùng cross-validation hay nhiều seed.

## Tài liệu tham khảo

1. Canadian Institute for Cybersecurity, *Intrusion Detection Evaluation Dataset (CIC-IDS2017)*. <https://www.unb.ca/cic/datasets/ids-2017.html>
2. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *ICISSP*, 2018.
3. L. Breiman, “Random Forests,” *Machine Learning*, 45, 5–32, 2001.
4. scikit-learn: [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
