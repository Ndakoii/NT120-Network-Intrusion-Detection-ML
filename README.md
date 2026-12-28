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
  → giữ toàn bộ flow (tùy chọn giới hạn số flow / nhóm) → EDA
  → ánh xạ 6 nhóm nhãn + xử lý Inf/NaN + loại bản ghi trùng
  → chia phân tầng 70 / 15 / 15
  → Pipeline(Median Imputer → Classifier), trọng số lớp cho mất cân bằng
  → so sánh macro F1 trên validation → fit lại trên train + val → đánh giá test
```

## Cấu trúc repo

```text
NT120-Network-Intrusion-Detection-ML/
├── notebooks/
│   ├── NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb         # ★ Bản báo cáo: chạy trên toàn bộ dữ liệu, có đủ output
│   ├── NT120_DoAn_Nhom8_NetworkIntrusionDetection_Colab.ipynb   # Bản chạy trước đó trên Google Colab với mẫu ≤ 20.000 flow / nhóm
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

**Notebook dùng để báo cáo** là [`NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb`](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb): đủ 13 mục theo mẫu của giảng viên, chạy trên toàn bộ dữ liệu (CPU, máy cục bộ) và lưu kèm toàn bộ bảng, biểu đồ.
`NT120_DoAn_Nhom8_NetworkIntrusionDetection_Colab.ipynb` là bản chạy trước đó trên Google Colab với mẫu tối đa 20.000 flow mỗi nhóm.
Các notebook `01`–`05`, `src/` và `scripts/` là phần làm việc theo phân công, dùng cùng cấu hình lấy mẫu 20.000 flow mỗi nhóm.

## Cách chạy

### Cách 1 — Google Colab (khuyến nghị)

1. Tải `MachineLearningCSV.zip` từ [trang CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), giải nén và tải 8 file CSV lên
   `MyDrive/NT120-Group8/data/raw/` cho notebook báo cáo, hoặc `MyDrive/NT120/CICIDS2017/MachineLearningCSV/` cho các notebook `01`–`05` (chi tiết ở [data/README.md](data/README.md)).
2. Mở [notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb) bằng Colab
   → **Runtime → Run all** → cấp quyền Google Drive khi được hỏi. Không cần GPU. Notebook báo cáo dùng toàn bộ dữ liệu nên cần nhiều RAM;
   nếu Colab không đủ, đặt `MAX_ROWS_PER_CLASS = 20_000` (kết quả khi đó tương ứng với bản lấy mẫu).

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

**Chạy trên toàn bộ dữ liệu — kết quả dùng để báo cáo** (scikit-learn 1.10.0, NumPy 2.5.5, Pandas 3.1.2, máy cục bộ).
2.522.362 flow sau khi loại bản ghi trùng; validation 378.354 flow, test 378.355 flow (seed 42).

| Mô hình | Macro F1 (val) | Accuracy (val) | Macro F1 (test) | Accuracy (test) |
|---|---|---|---|---|
| **HistGradientBoosting** (được chọn) | **0,9683** | 0,9983 | **0,9797** | 0,9984 |
| Random Forest | 0,9607 | 0,9989 | 0,9759 | 0,9989 |
| Dummy (most frequent) | 0,1513 | 0,8312 | — | — |

Kết quả theo từng nhóm của HistGradientBoosting trên test:

| Nhóm | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BENIGN | 1,0000 | 0,9981 | 0,9990 | 314.473 |
| Brute Force | 0,9985 | 0,9993 | 0,9989 | 1.373 |
| DoS/DDoS | 0,9940 | 0,9999 | 0,9969 | 48.265 |
| Infiltration | 0,8333 | 1,0000 | 0,9091 | 5 |
| Other Attack | 0,9773 | 0,9996 | 0,9883 | 13.918 |
| Web Attack | 0,9815 | 0,9907 | 0,9860 | 321 |

- Flow tấn công bị dự đoán thành `BENIGN` trên test: HistGradientBoosting 2, Random Forest 126. Ngược lại, HistGradientBoosting báo nhầm 606 flow `BENIGN`, Random Forest 265.
- Kiểm tra overfitting: macro F1 train 0,9731 so với validation 0,9683 (chênh lệch 0,0049).

#### Các lần chạy trước với mẫu ≤ 20.000 flow / nhóm

Mẫu 66.306 flow sau làm sạch; validation và test mỗi tập 9.946 flow (seed 42).

**Chạy trên Google Colab** (scikit-learn 1.6.1, NumPy 2.4.6, Pandas 2.2.3):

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

Kết quả theo từng nhóm của HistGradientBoosting trên test (lần chạy cục bộ, có lấy mẫu):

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

Bảng đầy đủ của lần chạy toàn bộ dữ liệu nằm ở mục 6–7 của notebook báo cáo; `results/metrics/` thuộc lần chạy có lấy mẫu.

## Hạn chế

- Nhóm `Other Attack` chủ yếu là `PortScan`; `Bot` (1.966 flow) và `Heartbleed` (11 flow) chiếm tỷ lệ rất nhỏ nên chưa được đánh giá riêng.
- Chưa huấn luyện phiên bản không dùng trọng số lớp để đo riêng tác dụng của trọng số.
- `Infiltration` chỉ có 36 flow (5 flow trên test) nên chỉ số của lớp này dao động mạnh.
- Phần lớn nhóm tấn công gắn với đúng một cổng đích (DoS/DDoS, Web Attack → 80; FTP → 21; SSH → 22); giữ `Destination Port` có thể khiến mô hình học theo kịch bản ghi thay vì hành vi luồng.
- CIC-IDS2017 là benchmark trong môi trường cố định; chưa kiểm chứng trên dữ liệu khác (CIC-IDS2018…), chưa dùng cross-validation hay nhiều seed.

## Tài liệu tham khảo

1. Canadian Institute for Cybersecurity, *Intrusion Detection Evaluation Dataset (CIC-IDS2017)*. <https://www.unb.ca/cic/datasets/ids-2017.html>
2. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *ICISSP*, 2018.
3. L. Breiman, “Random Forests,” *Machine Learning*, 45, 5–32, 2001.
4. scikit-learn: [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
