# Code đồ án CS115: phát hiện giao dịch thẻ gian lận bằng Trees, Forests, Bagging, Boosting

Thư mục này gom **toàn bộ code** của đồ án về một chỗ, xếp theo đúng thứ tự chạy.
Mỗi file chỉ có 1 bản (các bản trùng ở nhiều nơi đã được gộp). Dữ liệu và kết quả **không** nằm ở đây,
chúng vẫn ở chỗ cũ trong thư mục gốc dự án (`D:\CS115`), code tự tìm tới.

## 1. Cấu trúc thư mục

```
code_tong_hop/
├── README.md                    file này
├── requirements.txt             danh sách thư viện cần cài
│
├── 1_tien_xu_ly/                BƯỚC 1: làm sạch dữ liệu + tạo đặc trưng
│   ├── preprocessing.py         đọc train.csv/test.csv, làm sạch, chia train/valid 80/20, vẽ biểu đồ EDA
│   ├── features.py              thư viện tạo 24 đặc trưng mới (preprocessing.py gọi tới, không chạy riêng)
│   ├── sanity_check.py          thử nhanh 4 họ cây để kiểm tra không rò rỉ dữ liệu, đo tác dụng của đặc trưng mới
│   └── make_report.py           xuất báo cáo PDF tiền xử lý (Bao_cao_tien_xu_ly.pdf)
│
├── 2_baseline_logistic/         BƯỚC 2: mô hình mốc để so sánh
│   └── logistic_baseline.py     Logistic Regression trên dữ liệu gốc và dữ liệu đã xử lý
│
├── 3_huan_luyen/                BƯỚC 3: huấn luyện lưới 394 cấu hình cây/rừng/bagging/boosting
│   ├── core.py                  dựng mô hình từ (họ, siêu tham số), tính ~25 chỉ số đánh giá (dùng chung máy + Kaggle)
│   ├── grid.py                  định nghĩa lưới siêu tham số (quét từng tham số + tìm ngẫu nhiên)
│   ├── run_local.py             chạy lưới trên máy mình (bỏ qua cấu hình đã xong, chạy tiếp được)
│   ├── extras.py                thêm Logistic Regression, 3 Voting, 2 Stacking từ các mô hình tốt nhất
│   ├── orchestrator.py          (tuỳ chọn) tự đẩy job lên 3 tài khoản Kaggle, theo dõi, tải kết quả về
│   ├── kernel_main.py           phần "main" của script chạy trên Kaggle (orchestrator ghép với core.py)
│   ├── RUN_ALL.bat, STATUS.bat  bấm đúp để chạy orchestrator / xem tiến độ
│   ├── accounts.example.json    file MẪU tài khoản Kaggle (không có token thật)
│   └── HUONG_DAN.txt, CHAY_LOCAL.txt   hướng dẫn gốc của bước này
│
├── 4_kaggle_notebooks/          BƯỚC 4: chạy 118 cấu hình nặng nhất trên Kaggle
│   ├── build_notebooks.py       sinh 14 notebook dot2 từ code + danh sách cấu hình trong dot1
│   ├── dot1_notebooks/          bản đầu: 3 notebook chia 118 cấu hình + 1 notebook tổng hợp
│   ├── dot2_notebooks/          bản đã chạy thật: train01..train14 (mỗi cái 1 họ mô hình) + summary
│   │                            mỗi thư mục có .ipynb + kernel-metadata.json; manifest.json = cấu hình nào ở notebook nào
│   └── HUONG_DAN_KAGGLE.txt     hướng dẫn đưa dataset + notebook lên Kaggle bằng tay
│
├── 5_phan_tich/                 BƯỚC 5: gộp kết quả, vẽ đồ thị, bảng Excel, file nộp bài
│   ├── analyze.py               đọc all_results.jsonl + dự đoán -> figures/*.png, Ket_qua_mo_hinh.xlsx, TOM_TAT.md, submission_*.csv
│   └── merge_analyze.py         gộp 283 kết quả cũ + output 14 notebook Kaggle, rồi gọi analyze.py
│
└── 6_bao_cao/                   BƯỚC 6: báo cáo thống kê kết quả mô hình
    ├── sweeps.py                vẽ biểu đồ quét siêu tham số (thư viện, 2 file dưới gọi tới)
    ├── build_pdf2.py            xuất Thong_ke_ket_qua_mo_hinh.pdf (96 trang)
    ├── build_xlsx2.py           xuất Thong_ke_mo_hinh.xlsx (35 sheet)
    ├── kaggle_ids.txt           118 mã cấu hình đã chạy trên Kaggle (để ghi "nơi chạy" trong báo cáo)
    └── ban_cu/                  build_pdf.py, build_xlsx.py: bản báo cáo đầu tiên, đã được bản "2" thay thế
```

## 2. Thứ tự chạy

Mở cửa sổ lệnh **tại thư mục gốc dự án** rồi chạy lần lượt (thật ra chạy ở đâu cũng được, code tự tìm thư mục gốc):

```bat
cd /d D:\CS115
pip install -r code_tong_hop\requirements.txt

:: BƯỚC 1 - Tiền xử lý (~1 phút)
python code_tong_hop\1_tien_xu_ly\preprocessing.py
python code_tong_hop\1_tien_xu_ly\sanity_check.py
python code_tong_hop\1_tien_xu_ly\make_report.py

:: BƯỚC 2 - Baseline Logistic Regression (~1 phút)
python code_tong_hop\2_baseline_logistic\logistic_baseline.py

:: BƯỚC 3 - Huấn luyện trên máy (rất lâu: nhiều giờ, chạy lại sẽ làm tiếp phần chưa xong)
python code_tong_hop\3_huan_luyen\run_local.py --workers 4 --threads 1
python code_tong_hop\3_huan_luyen\extras.py

:: BƯỚC 4 - (Tuỳ chọn) chạy phần nặng trên Kaggle: xem 4_kaggle_notebooks\HUONG_DAN_KAGGLE.txt
::          hoặc tự động: điền token vào D:\CS115\modeling\accounts.json rồi bấm đúp 3_huan_luyen\RUN_ALL.bat

:: BƯỚC 5 - Phân tích (~30 giây)
python code_tong_hop\5_phan_tich\analyze.py
::   nếu có output Kaggle: python code_tong_hop\5_phan_tich\merge_analyze.py <thư mục train01..train14> <thư mục làm việc>

:: BƯỚC 6 - Báo cáo thống kê (~1 phút). <KQ> = thư mục kết quả của bước 5
python code_tong_hop\6_bao_cao\build_pdf2.py <KQ> reports\Thong_ke_ket_qua_mo_hinh.pdf --fig2 reports\hinh_sieu_tham_so --kaggle-ids code_tong_hop\6_bao_cao\kaggle_ids.txt
python code_tong_hop\6_bao_cao\build_xlsx2.py <KQ> reports\Thong_ke_mo_hinh.xlsx --kaggle-ids code_tong_hop\6_bao_cao\kaggle_ids.txt
```

> Các lệnh trên **ghi đè** file cùng tên. Muốn giữ bản cũ thì đổi tên file ra trước, hoặc đổi tên file đầu ra trong lệnh.

### Mỗi bước đọc gì, ghi gì (đường dẫn tính từ `D:\CS115`)

| Bước | File | Đọc | Ghi ra |
|---|---|---|---|
| 1 | preprocessing.py | `train.csv`, `test.csv` | `data_clean\` (train/valid/test `.parquet` + `.csv`, `encoders.json`), `figures\01..08`, `reports\stats.json` |
| 1 | sanity_check.py | `data_clean\` | `reports\sanity_check.json`, `reports\rf_importance.json` |
| 1 | make_report.py | `reports\*.json` (gồm `comments.json` là phần nhận xét viết tay), `figures\` | `reports\Bao_cao_tien_xu_ly.pdf`, `figures\09..11` |
| 2 | logistic_baseline.py | `train.csv`, `data_clean\` | `reports\lr_baseline.json` |
| 3 | run_local.py, extras.py | `data_clean\` | `modeling\results\all_results.jsonl`, `modeling\results\preds\` |
| 3 | orchestrator.py | `data_clean\`, `modeling\accounts.json` | `modeling\runs\` (trạng thái), `modeling\results\` |
| 5 | analyze.py | `modeling\results\`, `data_clean\`, `reports\lr_baseline.json` | `modeling\results\figures\`, `Ket_qua_mo_hinh.xlsx`, `TOM_TAT.md`, `ket_qua_*.csv`, `submission_*.csv` |
| 6 | build_pdf2.py, build_xlsx2.py | thư mục kết quả bước 5 | file PDF/Excel + hình ở thư mục `--fig2` |

**Kết quả cuối (401 mô hình)** là Output của notebook Summary trên Kaggle, lưu ở thư mục `cs115_models_kaggle/`.
Báo cáo `Thong_ke_ket_qua_mo_hinh.pdf` và `Thong_ke_mo_hinh.xlsx` được dựng từ thư mục đó (dùng làm `<KQ>` ở bước 6).
Lưu ý: trong `D:\CS115\modeling\results\` hiện là bản 283 mô hình (trước khi chạy thêm trên Kaggle).

## 3. Khác gì so với file gốc

Code giữ nguyên, chỉ sửa **đường dẫn** để chạy được từ chỗ mới. Mỗi chỗ sửa có ghi chú `[code_tong_hop]` trong file:

* Các file ở bước 1, 2, 3, 5 tự tìm thư mục gốc dự án (thư mục cha gần nhất có `data_clean\` hoặc `train.csv`).
  Muốn chỉ định thư mục khác thì đặt biến môi trường `CS115_ROOT`.
* `run_local.py`, `extras.py`, `analyze.py`, `orchestrator.py` vẫn ghi kết quả vào `D:\CS115\modeling\results\` như trước
  (không để kết quả lẫn vào thư mục code).
* `orchestrator.py` đọc token ở `D:\CS115\modeling\accounts.json` và gọi `analyze.py` ở `5_phan_tich\`.
* `build_notebooks.py`, `merge_analyze.py`: bản gốc dùng đường dẫn tạm trên máy chủ Claude, nay đọc file cạnh nó / nhận tham số dòng lệnh.
* `build_pdf2.py`, `ban_cu\build_pdf.py`: thêm dự phòng font, trên Windows dùng font DejaVu đi kèm matplotlib (bản gốc chỉ chạy trên Linux).
* `HUONG_DAN.txt`, `CHAY_LOCAL.txt`, `HUONG_DAN_KAGGLE.txt`: thêm 1 dòng ghi chú ở đầu về vị trí mới.

**Đã chạy thử** bản mới trên bản sao dữ liệu: `preprocessing.py` ra `data_clean` giống hệt bản cũ; `logistic_baseline.py` và
`run_local.py` (DT_001, RF_001) ra đúng các chỉ số cũ; `analyze.py` ra bảng 283 mô hình và file nộp bài giống hệt;
`build_notebooks.py` sinh lại đúng 14 notebook; `build_pdf2.py` + `build_xlsx2.py` ra PDF 96 trang và Excel 35 sheet trùng nội dung với bản hiện có.
`extras.py` và `orchestrator.py` (cần Kaggle) chỉ kiểm tra đường dẫn, chưa chạy thật.

## 4. Lấy từ đâu (các bản trùng đã gộp)

Các file trùng đều giống hệt nhau từng byte, nên chỉ giữ 1 bản. File gốc ở chỗ cũ **vẫn còn nguyên**, không xoá gì.

| File trong code_tong_hop | Bản gốc (giống hệt nhau) |
|---|---|
| 1_tien_xu_ly/preprocessing.py, make_report.py | `D:\CS115\` = `cs115_report\tien_xu_ly\` |
| 1_tien_xu_ly/features.py, sanity_check.py | `D:\CS115\` |
| 2_baseline_logistic/logistic_baseline.py | `D:\CS115\` = `lr_baseline\` |
| 3_huan_luyen/core.py, grid.py, kernel_main.py | `D:\CS115\modeling\` = `kaggle_upload\dataset\code\` |
| 3_huan_luyen/run_local.py, extras.py | `D:\CS115\modeling\` = `kaggle_upload\dataset\code\` = `cs115_models\` |
| 3_huan_luyen/orchestrator.py, RUN_ALL.bat, STATUS.bat, HUONG_DAN.txt | `D:\CS115\modeling\` |
| 3_huan_luyen/CHAY_LOCAL.txt | `D:\CS115\modeling\` = `cs115_models\` |
| 4_kaggle_notebooks/build_notebooks.py | `kaggle_upload_v2\build_notebooks.py` = `cs115_report\build.py` |
| 4_kaggle_notebooks/dot1_notebooks/, HUONG_DAN_KAGGLE.txt | `kaggle_upload\notebooks\`, `kaggle_upload\` |
| 4_kaggle_notebooks/dot2_notebooks/ | `kaggle_upload_v2\` |
| 5_phan_tich/analyze.py | `D:\CS115\modeling\` = `kaggle_upload\dataset\code\` = `cs115_models\` |
| 5_phan_tich/merge_analyze.py | `cs115_report\` |
| 6_bao_cao/* | `cs115_report\` |

**Không đưa vào:** `modeling\accounts.json` (chứa token Kaggle, đừng nộp/chia sẻ file này), dữ liệu (`train.csv`, `test.csv`,
`data_clean\`, `kaggle_upload\dataset\`), kết quả và báo cáo đã xuất (`modeling\results\`, `cs115_models*\`, `reports\`, `figures\`),
thư mục tạm `_tam_kaggle\` và `__pycache__\`.

`kaggle_upload\dataset\code\` vẫn giữ ở chỗ cũ vì đó là bản code đã upload lên Kaggle cùng dataset.
