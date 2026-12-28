# Dữ liệu — CIC-IDS2017

Repo **không** chứa dữ liệu thô (khoảng 2,8 triệu flow, hơn 800 MB sau khi giải nén).

## Cách tải

1. Vào trang chính thức: <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Tải gói `MachineLearningCSV.zip` (CSV dành cho học máy, đặc trưng trích xuất bằng CICFlowMeter).
3. Giải nén để có cấu trúc:

```text
data/raw/MachineLearningCSV/
├── Monday-WorkingHours.pcap_ISCX.csv
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── Wednesday-workingHours.pcap_ISCX.csv
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
├── Friday-WorkingHours-Morning.pcap_ISCX.csv
├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
└── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

Code tự tìm mọi file `.csv` trong thư mục (kể cả thư mục con), nên tên file có thể khác đôi chút.
Các notebook đọc toàn bộ `data/raw/`, nên đặt CSV thẳng trong `data/raw/` cũng được; khi đó chạy script bằng `python scripts/train.py --data-dir data/raw`.

## Trên Google Colab

Đặt các CSV vào `MyDrive/NT120/CICIDS2017/MachineLearningCSV` — notebook tự gắn Google Drive và đọc từ đó.

## Ánh xạ nhãn

| Nhãn gốc | Nhóm |
|---|---|
| BENIGN | `BENIGN` |
| DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest, DDoS | `DoS/DDoS` |
| FTP-Patator, SSH-Patator | `Brute Force` |
| Web Attack – Brute Force / XSS / Sql Injection | `Web Attack` |
| Infiltration | `Infiltration` |
| Bot, PortScan, Heartbleed | `Other Attack` |
