# NT120 — Network Intrusion Detection from Flow-Based Features using Machine Learning

**Phát hiện xâm nhập mạng từ đặc trưng luồng bằng học máy có giám sát**

Đồ án môn học **NT120 — Nhập môn Trí tuệ nhân tạo cho Mạng máy tính và An toàn thông tin**

| | |
|---|---|
| **Lớp / Nhóm** | NT120.R12 — Nhóm 8 |
| **Giảng viên hướng dẫn** | TS. Huỳnh Văn Đặng, ThS. Nguyễn Khánh Thuật |
| **Học kỳ** | HK1 (2026–2027) |

| MSSV | Họ và tên | Phụ trách chính |
|---|---|---|
| 24520862 | Nguyễn Đình Anh Khôi | Chuẩn bị dữ liệu, EDA, HistGradientBoosting, Dummy baseline |
| 24520871 | Trần Minh Khôi | Tiền xử lý, chia tập, xử lý mất cân bằng, Random Forest |

**Xem nhanh:** [Notebook báo cáo](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb) · [Slide thuyết trình](docs/slides/NT120_Nhom8_Slide.pptx) · [Bảng kết quả](results/metrics/) · [Hình kết quả](results/figures/)

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Bài toán](#2-bài-toán)
3. [Dữ liệu](#3-dữ-liệu)
4. [Phương pháp](#4-phương-pháp)
5. [Kết quả](#5-kết-quả)
6. [Hạn chế và hướng phát triển](#6-hạn-chế-và-hướng-phát-triển)
7. [Cấu trúc repo](#7-cấu-trúc-repo)
8. [Cách chạy](#8-cách-chạy)
9. [Tài liệu tham khảo](#9-tài-liệu-tham-khảo)

## 1. Tóm tắt

Đồ án phân loại luồng mạng (flow) trong bộ dữ liệu CIC-IDS2017 thành sáu nhóm, so sánh **Random Forest** và **HistGradientBoosting** với mốc `DummyClassifier`.

- Dùng toàn bộ **2.830.743 flow**, còn **2.522.362 flow** sau khi loại bản ghi trùng.
- **HistGradientBoosting** được chọn theo macro F1 trên validation (0,9683 so với 0,9607).
- Trên test, mô hình được chọn đạt **macro F1 0,9797** và chỉ dự đoán nhầm **2 / 63.882** flow tấn công thành bình thường.

## 2. Bài toán

- **Dạng bài toán:** phân loại đa lớp có giám sát.
- **Đầu vào:** 78 đặc trưng số của một flow do CICFlowMeter trích xuất (thời lượng, số gói, số byte, tốc độ, inter-arrival time, cờ TCP…). Không dùng nội dung gói tin.
- **Đầu ra:** một trong sáu nhóm lưu lượng.

| Nhóm | Nhãn gốc được gom | Số flow sau làm sạch |
|---|---|---|
| `BENIGN` | BENIGN | 2.096.484 |
| `DoS/DDoS` | DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest, DDoS | 321.764 |
| `Other Attack` | PortScan, Bot, Heartbleed | 92.783 |
| `Brute Force` | FTP-Patator, SSH-Patator | 9.152 |
| `Web Attack` | Web Attack – Brute Force, XSS, Sql Injection | 2.143 |
| `Infiltration` | Infiltration | 36 |

## 3. Dữ liệu

[CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) của Canadian Institute for Cybersecurity, gói `MachineLearningCSV.zip`: 8 file CSV, 15 nhãn gốc. Dữ liệu thô không nằm trong repo; cách tải ở [data/README.md](data/README.md).

Những điểm chính từ EDA trên toàn bộ dữ liệu:

| Phát hiện | Số liệu | Ảnh hưởng đến cách làm |
|---|---|---|
| Mất cân bằng nghiêm trọng | `BENIGN` chiếm 80,30%; `Heartbleed` chỉ có 11 flow | Dùng trọng số lớp, đánh giá bằng macro F1 |
| Bản ghi trùng lặp | 308.381 dòng (10,89%); `SSH-Patator` 45,4%, `PortScan` 42,9% | Loại trùng **trước** khi chia tập |
| Giá trị thiếu, vô hạn | `Flow Bytes/s`: 1.358 NaN, 1.509 Inf; `Flow Packets/s`: 2.867 Inf; đều khi `Flow Duration = 0` | Đổi Inf thành NaN, điền trung vị trong Pipeline |
| Gắn với phiên ghi | Mỗi nhãn tấn công chỉ xuất hiện trong một file | Nêu trong hạn chế |
| Gắn với cổng đích | 12 / 14 nhãn tấn công có gần 100% flow vào một cổng | Giữ `Destination Port`, nêu trong hạn chế |
| Nhãn mâu thuẫn | 698 vector đặc trưng có hơn một nhãn | Không mô hình nào phân loại đúng toàn bộ |
| Đặc trưng dư thừa | 8 cột hằng số, 39 cặp có \|r\| ≥ 0,95 | Mô hình cây chịu được, chưa loại bớt |

| Phân bố nhãn gốc | Số flow theo file và nhãn |
|---|---|
| ![Phân bố nhãn gốc](results/figures/eda_raw_label_distribution.png) | ![Nhãn theo file](results/figures/eda_labels_by_file.png) |

## 4. Phương pháp

```text
8 file CSV (đọc theo chunk 100.000 dòng)
  → EDA trên dữ liệu gốc
  → ánh xạ 15 nhãn thành 6 nhóm, đổi Inf thành NaN, loại bản ghi trùng
  → chia phân tầng 70 / 15 / 15 (seed 42)
  → Pipeline: điền trung vị → mô hình có trọng số lớp
  → so sánh macro F1 trên validation, chọn mô hình
  → huấn luyện lại trên train + validation → đánh giá trên test
```

**Chia tập**

| Tập | Số flow | `Infiltration` | Mục đích |
|---|---|---|---|
| Train | 1.765.653 | 25 | Huấn luyện |
| Validation | 378.354 | 6 | Chọn mô hình |
| Test | 378.355 | 5 | Đánh giá cuối, không dùng để chọn mô hình |

**Mô hình**

| Mô hình | Cách học | Tham số chính | Thời gian huấn luyện |
|---|---|---|---|
| HistGradientBoosting | Các cây nối tiếp, cây sau sửa lỗi cây trước | `max_iter=150`, `learning_rate=0.08`, `max_leaf_nodes=31`, `min_samples_leaf=30`, `l2_regularization=1.0`, `early_stopping=True`, `class_weight="balanced"` | 101,7 giây |
| Random Forest | Nhiều cây độc lập, tổng hợp dự đoán | `n_estimators=150`, `min_samples_leaf=2`, `class_weight="balanced_subsample"` | 455,1 giây |
| Dummy | Luôn đoán nhóm phổ biến nhất | `strategy="most_frequent"` | — |

**Vì sao dùng macro F1?** Macro F1 là trung bình F1 của sáu nhóm, nhóm hiếm được tính ngang nhóm đông. Accuracy dễ gây hiểu nhầm: Dummy không phát hiện được tấn công nào nhưng accuracy vẫn là 0,8312.

## 5. Kết quả

Kết quả chạy trên toàn bộ dữ liệu, lấy từ [notebook báo cáo](notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb) (scikit-learn 1.10.0, NumPy 2.5.5, Pandas 3.1.2).

### 5.1 So sánh tổng hợp

| Mô hình | Macro F1 (val) | Accuracy (val) | Macro F1 (test) | Accuracy (test) |
|---|---|---|---|---|
| **HistGradientBoosting** (được chọn) | **0,9683** | 0,9983 | **0,9797** | 0,9984 |
| Random Forest | 0,9607 | 0,9989 | 0,9759 | 0,9989 |
| Dummy | 0,1513 | 0,8312 | — | — |

### 5.2 Theo từng nhóm trên test

HGB: HistGradientBoosting, RF: Random Forest.

| Nhóm | Số flow | HGB Precision | HGB Recall | HGB F1 | RF Precision | RF Recall | RF F1 |
|---|---|---|---|---|---|---|---|
| BENIGN | 314.473 | 1,0000 | 0,9981 | 0,9990 | 0,9996 | 0,9992 | 0,9994 |
| DoS/DDoS | 48.265 | 0,9940 | 0,9999 | 0,9969 | 0,9983 | 0,9986 | 0,9985 |
| Brute Force | 1.373 | 0,9985 | 0,9993 | 0,9989 | 1,0000 | 0,9964 | 0,9982 |
| Web Attack | 321 | 0,9815 | 0,9907 | 0,9860 | 0,9904 | 0,9688 | 0,9795 |
| Infiltration | 5 | 0,8333 | 1,0000 | 0,9091 | 1,0000 | 0,8000 | 0,8889 |
| Other Attack | 13.918 | 0,9773 | 0,9996 | 0,9883 | 0,9863 | 0,9961 | 0,9912 |

### 5.3 Phân tích lỗi trên test

| Loại lỗi | HistGradientBoosting | Random Forest |
|---|---|---|
| Báo nhầm `BENIGN` thành tấn công | 606 (0,19%) | **265 (0,08%)** |
| Bỏ sót tấn công (đoán thành `BENIGN`) | **2** | 126 |
| Nhầm giữa các nhóm tấn công | 15 | 11 |
| Tổng số lỗi | 623 | **402** |

![Confusion matrix chuẩn hóa của HistGradientBoosting trên test](results/figures/confusion_matrix_test_HistGradientBoosting.png)

Theo nhãn gốc ([07_Error_Analysis](notebooks/07_Error_Analysis.ipynb)), lỗi bỏ sót của Random Forest tập trung ở `DoS Hulk` (56 flow) và `Bot` (45 / 298 flow). HistGradientBoosting nhận đúng cả 298 flow `Bot`. Có 277 flow bị cả hai mô hình dự đoán sai.

![Số lỗi trên test theo loại](results/figures/error_types_test.png)

### 5.4 Nhận xét

- **Hai mô hình sai theo hai kiểu khác nhau.** Random Forest có ít lỗi hơn và ít báo nhầm hơn; HistGradientBoosting bỏ sót ít tấn công hơn. Với phát hiện xâm nhập, bỏ sót thường nguy hiểm hơn báo nhầm.
- **Chưa thể kết luận mô hình nào vượt trội.** Chênh lệch macro F1 trên test chỉ là 0,0038 và 89% đến từ `Infiltration`, nhóm chỉ có 5 flow trong test. Nếu bỏ nhóm này, hai mô hình gần bằng nhau (0,9938 và 0,9934).
- **Chưa thấy overfitting đáng kể.** Macro F1 của HistGradientBoosting trên train là 0,9731, chênh 0,0049 so với validation.

## 6. Hạn chế và hướng phát triển

**Hạn chế**

- Giữ `Destination Port` có thể khiến mô hình học theo cổng của kịch bản ghi thay vì hành vi luồng; nhóm chưa thử bỏ cột này để đo ảnh hưởng.
- `Infiltration` chỉ có 36 flow nên chỉ số của nhóm này dao động mạnh.
- `Other Attack` chủ yếu là `PortScan`; `Bot` (1.966 flow gốc) và `Heartbleed` (11 flow) không có chỉ số riêng trong bài toán sáu nhóm.
- Chưa huấn luyện phiên bản không dùng trọng số lớp để đo riêng tác dụng của trọng số.
- Chưa tinh chỉnh siêu tham số, chưa dùng cross-validation hay nhiều seed.
- Chưa kiểm chứng trên bộ dữ liệu khác hoặc mạng thật.

**Hướng phát triển**

- Huấn luyện lại khi bỏ `Destination Port` để đo mức phụ thuộc.
- Thử trên CIC-IDS2018 hoặc bộ dữ liệu flow độc lập.
- Tinh chỉnh siêu tham số kết hợp cross-validation, so sánh thêm XGBoost, LightGBM.
- Phân tích riêng từng loại tấn công và xử lý lớp cực hiếm.
- Nhận flow mới từ CICFlowMeter và dự đoán gần thời gian thực.

## 7. Cấu trúc repo

```text
NT120-Network-Intrusion-Detection-ML/
├── notebooks/
│   ├── NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb         # ★ Bản báo cáo: toàn bộ dữ liệu, có đủ output
│   ├── NT120_DoAn_Nhom8_NetworkIntrusionDetection_Colab.ipynb   # Bản chạy trước, lấy mẫu ≤ 20.000 flow / nhóm
│   ├── 01_Dataset_EDA.ipynb           # Mục 3: kiểm tra dataset, EDA
│   ├── 02_Preprocessing.ipynb         # Mục 4: làm sạch, chia tập
│   ├── 03_HistGradientBoosting.ipynb  # Mục 5.3.2: huấn luyện HistGradientBoosting
│   ├── 04_RandomForest.ipynb          # Mục 5.3.1: huấn luyện Random Forest
│   ├── 05_Model_Comparison.ipynb      # Mục 5.2, 5.4, 6, 7, 11: so sánh, đánh giá test
│   ├── 06_Dummy_Baseline.ipynb        # Mục 6.4: Dummy theo từng nhóm, so với hai mô hình
│   └── 07_Error_Analysis.ipynb        # Phân tích lỗi trên test theo nhãn gốc
├── docs/slides/
│   └── NT120_Nhom8_Slide.pptx         # Slide thuyết trình (31 slide, có ghi chú)
├── results/
│   ├── figures/                       # Biểu đồ EDA, confusion matrix, phân tích lỗi
│   └── metrics/                       # Bảng EDA (eda_*), kết quả validation, test, phân tích lỗi (error_*)
├── src/nids/                          # Pipeline tách module
│   ├── config.py                      # Seed, đường dẫn, tham số chia tập
│   ├── data.py                        # Đọc CSV theo chunk, ánh xạ nhãn, lấy mẫu
│   ├── preprocessing.py               # Làm sạch, chia train / val / test
│   ├── models.py                      # Random Forest, HistGradientBoosting, Dummy
│   └── evaluation.py                  # Metric theo lớp, confusion matrix
├── scripts/train.py                   # Chạy pipeline từ dòng lệnh
├── data/                              # Hướng dẫn tải dữ liệu; đặt CSV vào data/raw/ (không đưa lên Git)
├── models/                            # Mô hình .joblib (tạo khi chạy, không đưa lên Git)
├── requirements.txt
└── README.md
```

> **Dữ liệu dùng trong repo.** Notebook báo cáo, các notebook `01`–`07`, `scripts/train.py`, slide và `results/` đều dùng **toàn bộ dữ liệu**. Các notebook `01`–`07` được chạy độc lập với notebook báo cáo, cho kết quả trùng khớp; chỉ thời gian huấn luyện khác vì phụ thuộc phần cứng. Riêng bản `_Colab` là lần chạy trước, lấy mẫu tối đa 20.000 flow mỗi nhóm, nên số liệu bên trong khác với mục 5.

## 8. Cách chạy

Notebook báo cáo đã lưu sẵn kết quả, có thể mở xem ngay trên GitHub. Các bước dưới đây chỉ cần khi muốn chạy lại.

### 8.1 Cài đặt

```bash
git clone https://github.com/Ndakoii/NT120-Network-Intrusion-Detection-ML.git
cd NT120-Network-Intrusion-Detection-ML
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tải `MachineLearningCSV.zip` và giải nén vào `data/raw/MachineLearningCSV/` theo [data/README.md](data/README.md).

### 8.2 Notebook báo cáo

```bash
jupyter notebook notebooks/NT120_DoAn_Nhom8_NetworkIntrusionDetection.ipynb
```

Chọn **Restart & Run All**. Notebook dùng toàn bộ dữ liệu nên cần nhiều RAM; nếu không đủ, đặt `MAX_ROWS_PER_CLASS = 20_000` ở mục 3.2, khi đó kết quả sẽ khác mục 5.

Nếu mở bằng Google Colab, đặt 8 file CSV vào `MyDrive/NT120-Group8/data/raw/` rồi chọn **Runtime → Run all**. Không cần GPU.

### 8.3 Notebook làm việc `01`–`07` (tùy chọn)

Bộ notebook này tách pipeline thành từng bước, dữ liệu được bàn giao qua `results/splits/` và `models/`.

| Thứ tự | Notebook | Cần chạy trước |
|---|---|---|
| 1 | `01_Dataset_EDA` | — |
| 2 | `02_Preprocessing` | 01 |
| 3 | `03_HistGradientBoosting`, `04_RandomForest` (thứ tự tùy ý) | 02 |
| 4 | `05_Model_Comparison` | 02, 03, 04 |
| 5 | `06_Dummy_Baseline`, `07_Error_Analysis` (thứ tự tùy ý) | 02, 05 |

Trên Google Colab, các notebook này đọc dữ liệu từ `MyDrive/NT120/CICIDS2017/MachineLearningCSV/`.

### 8.4 Script

```bash
python scripts/train.py                               # mặc định dùng toàn bộ dữ liệu
python scripts/train.py --data-dir data/raw           # nếu CSV nằm thẳng trong data/raw/
python scripts/train.py --max-rows-per-class 10000    # lấy mẫu để chạy nhanh, số liệu sẽ khác
python scripts/train.py --results-dir results_sample  # ghi kết quả ra thư mục khác
```

> Mặc định, notebook `01`–`07` và script ghi đè file cùng tên trong `results/`. Muốn lấy lại kết quả của báo cáo, chạy `git checkout -- results/`.

## 9. Tài liệu tham khảo

1. Canadian Institute for Cybersecurity, *Intrusion Detection Evaluation Dataset (CIC-IDS2017)*. <https://www.unb.ca/cic/datasets/ids-2017.html>
2. I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *ICISSP*, 2018.
3. L. Breiman, “Random Forests,” *Machine Learning*, 45, 5–32, 2001. <https://doi.org/10.1023/A:1010933404324>
4. scikit-learn: [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
