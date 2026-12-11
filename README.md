# Đồ án CS115 — Phát hiện Giao dịch Thẻ Gian lận (Trees, Forests, Bagging, Boosting & Model Benchmarking)

> **Môn học:** Toán cho Khoa học Máy tính (**CS115**) — **Nhóm 6**  
> **Thành viên thực hiện:**
> - **Nguyễn Triều Vỹ**
> - **Đoàn Minh Tuấn**
> - **Phùng Chấn Hưng**

---

## 📁 Cấu trúc Thư mục Dự án

Cấu trúc dưới đây phản ánh chính xác các tệp và thư mục hiện có trong dự án:

```text
Đồ án CS115/
├── .gitignore                                     # Loại trừ dữ liệu (.csv, .parquet, .zip), token & output chạy
├── README.md                                      # Tài liệu tổng quan dự án (file này)
│
├── Benchmark_with_other_models/                   # Đối sánh đa mô hình (Tree, Linear, Bayesian, Deep Tabular)
│   ├── Báo Cáo Nghiệm Thu Đánh Giá Mô Hình (Model Benchmarking) - CS115.docx
│   └── Data_preprocessing/
│       ├── Data_preprocessing.docx                # Báo cáo thiết kế 2 nhánh tiền xử lý (Linear/Bayes & Deep Tabular)
│       └── benchmark_figure/                      # 7 biểu đồ nghiệm thu benchmark (CPU vs. GPU)
│           ├── Copy of 01_accuracy_ranked_grid.png
│           ├── Copy of 02_overfitting_gap_ranked.png
│           ├── Copy of 03_inference_scaling_labeled.png
│           ├── Copy of 04_efficiency_cpu_vs_gpu.png
│           ├── Copy of 05_tradeoff_pareto_clear.png
│           ├── Copy of 06_train_to_inference_ratio_sml.png
│           └── Copy of 07_final6_summary_table.png
│
├── code/
│   └── code_tong_hop/                             # Toàn bộ mã nguồn pipeline 6 bước (chi tiết tại code/code_tong_hop/README.md)
│       ├── README.md                              # Hướng dẫn chi tiết cách chạy từng bước & đường dẫn I/O
│       ├── requirements.txt                       # Danh sách thư viện Python cho pipeline
│       │
│       ├── 1_tien_xu_ly/                          # Bước 1: EDA, làm sạch dữ liệu & tạo 48 đặc trưng
│       │   ├── preprocessing.py                   # Đọc train.csv/test.csv, chia train/valid 80/20, vẽ EDA
│       │   ├── features.py                        # Tạo 24 đặc trưng mới (tổng 48 biến) chống rò rỉ dữ liệu
│       │   ├── sanity_check.py                    # Kiểm tra rò rỉ nhãn & tác động bộ đặc trưng trên 4 họ cây
│       │   └── make_report.py                     # Xuất báo cáo PDF tiền xử lý (reports/Bao_cao_tien_xu_ly.pdf)
│       │
│       ├── 2_baseline_logistic/                   # Bước 2: Mô hình chuẩn đối sánh
│       │   └── logistic_baseline.py               # Logistic Regression trên dữ liệu gốc & dữ liệu đã xử lý
│       │
│       ├── 3_huan_luyen/                          # Bước 3: Huấn luyện lưới 394 cấu hình + 7 cấu hình bổ sung
│       │   ├── core.py                            # Dựng mô hình, tính ~25 chỉ số đánh giá (local & Kaggle)
│       │   ├── grid.py                            # Lưới 394 cấu hình (one-factor-at-a-time + random search)
│       │   ├── run_local.py                       # Chạy lưới trên máy local (hỗ trợ resume)
│       │   ├── extras.py                          # Thêm LogisticRegression, 3 Voting & 2 Stacking (tổng 401 cấu hình)
│       │   ├── orchestrator.py                    # Điều phối đẩy job tự động lên Kaggle qua API
│       │   ├── kernel_main.py                     # Phần main script khi chạy trên Kaggle
│       │   ├── RUN_ALL.bat                        # Script Windows chạy orchestrator
│       │   ├── STATUS.bat                         # Script Windows kiểm tra tiến độ job Kaggle
│       │   ├── accounts.example.json              # File mẫu cấu hình tài khoản Kaggle (không chứa token thật)
│       │   ├── CHAY_LOCAL.txt                     # Ghi chú chạy huấn luyện trên máy local
│       │   └── HUONG_DAN.txt                      # Hướng dẫn tổng quan bước huấn luyện
│       │
│       ├── 4_kaggle_notebooks/                    # Bước 4: Các notebook chạy 118 cấu hình nặng trên Kaggle
│       │   ├── build_notebooks.py                 # Sinh 14 notebook dot2 từ code & cấu hình
│       │   ├── HUONG_DAN_KAGGLE.txt               # Hướng dẫn upload dataset & chạy notebook thủ công
│       │   ├── dot1_notebooks/                    # Đợt 1: 3 notebook chia job + 1 notebook tổng hợp
│       │   │   ├── cs115-trees-con-lai-1.ipynb
│       │   │   ├── cs115-trees-con-lai-2.ipynb
│       │   │   ├── cs115-trees-con-lai-3.ipynb
│       │   │   └── cs115-tong-hop-ket-qua.ipynb
│       │   └── dot2_notebooks/                    # Đợt 2: 14 notebook train theo họ mô hình + summary
│       │       ├── manifest.json                  # Bản đồ ánh xạ cấu hình <-> notebook
│       │       ├── train01/ .. train14/           # Mỗi thư mục gồm file .ipynb và kernel-metadata.json
│       │       └── summary/                       # Notebook tổng hợp 401 mô hình (.ipynb + metadata)
│       │
│       ├── 5_phan_tich/                           # Bước 5: Gộp kết quả & xuất bảng/đồ thị/submission
│       │   ├── analyze.py                         # Đọc all_results.jsonl, tạo biểu đồ, Excel, TOM_TAT.md, submission
│       │   └── merge_analyze.py                   # Gộp kết quả local với output 14 notebook Kaggle rồi gọi analyze.py
│       │
│       └── 6_bao_cao/                             # Bước 6: Tạo báo cáo thống kê chi tiết
│           ├── sweeps.py                          # Vẽ biểu đồ quét từng siêu tham số
│           ├── build_pdf2.py                      # Xuất báo cáo PDF thống kê 96 trang
│           ├── build_xlsx2.py                     # Xuất bảng Excel thống kê 35 sheet
│           ├── kaggle_ids.txt                     # Danh sách 118 mã cấu hình chạy trên Kaggle
│           └── ban_cu/                            # Phiên bản cũ (build_pdf.py, build_xlsx.py)
│
├── figures/                                       # 9 biểu đồ EDA & kiểm tra tiền xử lý
│   ├── 01_target.png
│   ├── 02_numeric_by_class.png
│   ├── 03_boxplots.png
│   ├── 04_rate_categorical.png
│   ├── 05_rate_boolean.png
│   ├── 06_corr.png
│   ├── 07_univariate_auc.png
│   ├── 08_train_vs_test.png
│   └── 09_sanity_check.png
│
├── reports/                                       # Báo cáo chuyên đề & tổng hợp kết quả
│   ├── Bao_cao_tien_xu_ly.pdf                     # Báo cáo EDA, đặc trưng & sanity check
│   ├── Bao_Cao_Toan_Hoc_Bagging_va_Boosting.docx  # Cơ sở toán học Bagging, Boosting & biến thể
│   └── sieu_tham_so.docx                          # Phân tích lưới 401 cấu hình & tác động siêu tham số
│
└── SLIDE FINAL/
    └── CS115_R12_Slide_Tree_Forest_Bagging_Boosting-Nhom_6.pptx  # Slide báo cáo tổng kết Nhóm 6
```

> [!NOTE]
> Các tệp dữ liệu (`.csv`, `.parquet`, `.zip`), file chứa token (`accounts.json`) và thư mục sinh lúc chạy (`data_clean/`, `modeling/results/`, `modeling/runs/`) được loại trừ bởi [`.gitignore`](.gitignore) nên không nằm sẵn trong cây thư mục này.

---

## 🔗 Hạng mục trọng tâm (Benchmark với các họ mô hình khác & XGBoost)

### 1. Đối sánh đa mô hình — [`Benchmark_with_other_models/`](Benchmark_with_other_models/)
Mở rộng phạm vi đánh giá từ hệ thống mô hình cây sang các họ mô hình khác (**Linear**, **Bayesian**, **Deep Tabular**) trên cả **CPU** và **GPU**:

- **Hai nhánh tiền xử lý chuyên biệt** ([`Data_preprocessing.docx`](Benchmark_with_other_models/Data_preprocessing/Data_preprocessing.docx)):
  - **Pipeline 1 (Linear & Bayesian Models):** Sinh 2 đặc trưng (`n_risk_flags`, `amount_to_balance`), biến đổi `log1p` cho 5 cột đuôi dài, chuẩn hóa `StandardScaler` và **Out-of-Fold Target Encoding** (`cv=5`, `smooth=10.0`) cho 5 biến phân loại.
  - **Pipeline 2 (Deep Tabular Models):** Áp dụng `log1p` + `StandardScaler` cho 21 cột liên tục kết hợp **Label Encoding** cho 5 cột phân loại làm đầu vào tầng Entity Embedding.
- **Thực nghiệm 22 cấu hình mô hình (CPU vs. GPU):**
  - **Tree / Bagging / Boosting:** Random Forest (`sklearn` CPU & `cuML` GPU), XGBoost (CPU & CUDA `hist`), LightGBM (CPU & GPU).
  - **Linear & Bayesian (tối ưu Optuna 15 trials):** Logistic Regression (`None`, `L1`, `L2`, `ElasticNet`), Ridge Classifier, SGD Classifier, Gaussian Naive Bayes.
  - **Deep Tabular (GPU PyTorch):** TabNet (`pytorch-tabnet`), FT-Transformer và TabularResNet (`rtdl_revisiting_models`).
- **Nghiệm thu theo 4 trục tiêu chí** ([`Báo Cáo Nghiệm Thu Đánh Giá Mô Hình (Model Benchmarking) - CS115.docx`](Benchmark_with_other_models/B%C3%A1o%20C%C3%A1o%20Nghi%E1%BB%87m%20Thu%20%C4%90%C3%A1nh%20Gi%C3%A1%20M%C3%B4%20H%C3%ACnh%20%28Model%20Benchmarking%29%20-%20CS115.docx) và 7 biểu đồ trong [`benchmark_figure/`](Benchmark_with_other_models/Data_preprocessing/benchmark_figure/)):
  1. **Chất lượng dự đoán:** PR-AUC, ROC-AUC, F1-Score, Recall@FPR1%.
  2. **Khả năng tổng quát hóa:** Overfitting Gap (`Train PR-AUC - Valid PR-AUC`).
  3. **Hiệu suất phần cứng:** Train Time, Inference Latency ở 3 quy mô lô (Small = 1,000; Medium = 10,000; Large = toàn bộ tập test) và GPU Speedup.
  4. **Tính tối ưu vận hành:** Đường biên Pareto (PR-AUC vs. Inference Latency) và tỉ lệ chi phí `Train_Time / Inference_Time`.

### 2. Thuật toán XGBoost (Lưới siêu tham số & Thực nghiệm CPU/GPU)
- **Cơ sở toán học & Lưới siêu tham số** ([`reports/sieu_tham_so.docx`](reports/sieu_tham_so.docx), [`code/code_tong_hop/3_huan_luyen/grid.py`](code/code_tong_hop/3_huan_luyen/grid.py)):
  - Khảo sát tối ưu hóa xấp xỉ Taylor bậc hai của hàm mục tiêu kết hợp thành phần phạt cấu trúc lá $\Omega(f_t)$, chia bin theo histogram (`max_bin`), điều chuẩn L1/L2 (`reg_alpha`, `reg_lambda`), ngưỡng độ lợi tối thiểu (`gamma`), `scale_pos_weight`, `grow_policy=lossguide`, `booster=dart` và chế độ rừng song song **XGBoost-RF**.
  - Thực nghiệm tổng cộng **60 cấu hình XGBoost** + **6 cấu hình XGBoost-RF** trong lưới 394 cấu hình của đồ án, kèm 2 notebook chạy trên Kaggle ([`train12/`](code/code_tong_hop/4_kaggle_notebooks/dot2_notebooks/train12/) và [`train13/`](code/code_tong_hop/4_kaggle_notebooks/dot2_notebooks/train13/)).
- **Kết quả nổi bật của XGBoost:**
  - Trong lưới 401 cấu hình (48 đặc trưng): **`XGB_054`** đạt **PR-AUC = 0.5192** (thuộc nhóm dẫn đầu cùng LightGBM và Stacking/Voting).
  - Trong Benchmark 22 cấu hình CPU/GPU: **`XGBoost (GPU)`** đạt **PR-AUC = 0.5159**, **ROC-AUC = 0.9450** (đồng hạng nhất), dẫn đầu toàn bảng về **F1-Score = 0.5048** và **Recall@FPR1% = 0.5201**, kiểm soát quá khớp chặt (`Gap = +0.0067`), tăng tốc huấn luyện **14.2x** (`49.19s → 3.48s`) và suy luận **27.87x** (`4,286.0ms → 153.8ms` trên Large batch) — giữ vị trí cân bằng tối ưu nhất trên **đường biên Pareto**.

| Tài liệu & Mã nguồn liên quan | Mô tả |
|---|---|
| [`Benchmark_with_other_models/Báo Cáo Nghiệm Thu Đánh Giá Mô Hình (Model Benchmarking) - CS115.docx`](Benchmark_with_other_models/B%C3%A1o%20C%C3%A1o%20Nghi%E1%BB%87m%20Thu%20%C4%90%C3%A1nh%20Gi%C3%A1%20M%C3%B4%20H%C3%ACnh%20%28Model%20Benchmarking%29%20-%20CS115.docx) | Báo cáo nghiệm thu 7 biểu đồ & bảng Final 6 Models |
| [`Benchmark_with_other_models/Data_preprocessing/Data_preprocessing.docx`](Benchmark_with_other_models/Data_preprocessing/Data_preprocessing.docx) | Báo cáo thiết kế Pipeline 1 (Target Encoding) & Pipeline 2 (Label Encoding) |
| [`Benchmark_with_other_models/Data_preprocessing/benchmark_figure/`](Benchmark_with_other_models/Data_preprocessing/benchmark_figure/) | 7 biểu đồ đánh giá hiệu năng & độ chính xác CPU/GPU |
| [`code/code_tong_hop/3_huan_luyen/grid.py`](code/code_tong_hop/3_huan_luyen/grid.py) | Định nghĩa lưới 394 cấu hình (gồm 60 XGBoost & 6 XGBoost-RF) |
| [`code/code_tong_hop/4_kaggle_notebooks/dot2_notebooks/train12/`](code/code_tong_hop/4_kaggle_notebooks/dot2_notebooks/train12/) & [`train13/`](code/code_tong_hop/4_kaggle_notebooks/dot2_notebooks/train13/) | Kaggle notebooks huấn luyện các cấu hình XGBoost & XGBoost-RF |
| [`SLIDE FINAL/CS115_R12_Slide_Tree_Forest_Bagging_Boosting-Nhom_6.pptx`](SLIDE%20FINAL/CS115_R12_Slide_Tree_Forest_Bagging_Boosting-Nhom_6.pptx) | Slide trình bày tổng kết đồ án Nhóm 6 |

---

## 📌 Tổng quan toàn bộ Đồ án chung (`code/code_tong_hop/`)

### 1. Bài toán & Bộ dữ liệu
- **Mục tiêu:** Dự đoán xác suất giao dịch thẻ tín dụng là gian lận (`is_fraud ∈ {0, 1}`).
- **Nguồn dữ liệu gốc:** Kaggle Playground Series — [**`playground-series-s6e11`**](https://www.kaggle.com/competitions/playground-series-s6e11) *(không lưu CSV trong repo theo `.gitignore`)*.
- **Đặc điểm dữ liệu gốc (`train.csv`):**
  - **699,960** giao dịch với **24 đặc trưng gốc** (13 biến số, 5 biến phân loại: `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`, và 6 biến boolean), không có giá trị thiếu.
  - Mất cân bằng lớp nghiêm trọng: tỷ lệ gian lận chỉ **1.67%** (98.33% hợp lệ / 1.67% gian lận, tỷ lệ âm/dương ≈ 58.88:1), do đó **PR-AUC** là chỉ số đánh giá trọng tâm bên cạnh **ROC-AUC**, **F1-Score** và **Recall@FPR1%**.
  - Chia phân tầng (`stratify=is_fraud`, `random_state=42`) theo tỷ lệ **80/20** thành Train (**559,968** dòng) và Valid (**139,992** dòng).

### 2. Kiến trúc Pipeline 6 bước
Chi tiết từng file và luồng dữ liệu xem tại [`code/code_tong_hop/README.md`](code/code_tong_hop/README.md):

1. **Bước 1 — Tiền xử lý & Tạo đặc trưng ([`1_tien_xu_ly/`](code/code_tong_hop/1_tien_xu_ly/)):**
   - [`preprocessing.py`](code/code_tong_hop/1_tien_xu_ly/preprocessing.py) & [`features.py`](code/code_tong_hop/1_tien_xu_ly/features.py): Xây dựng thêm **24 đặc trưng mới** nâng tổng số lên **48 đặc trưng** (`full48`) theo 4 nhóm chống rò rỉ dữ liệu (theo dòng, thống kê nhóm trên train, tần suất trên train, và OOF Target Encoding 5-fold có làm trơn).
   - [`sanity_check.py`](code/code_tong_hop/1_tien_xu_ly/sanity_check.py): Kiểm tra rò rỉ nhãn và đo tác động của bộ đặc trưng mới trên 4 họ cây.
   - [`make_report.py`](code/code_tong_hop/1_tien_xu_ly/make_report.py): Xuất báo cáo [`reports/Bao_cao_tien_xu_ly.pdf`](reports/Bao_cao_tien_xu_ly.pdf) và các biểu đồ trong [`figures/`](figures/).
2. **Bước 2 — Mô hình Baseline ([`2_baseline_logistic/`](code/code_tong_hop/2_baseline_logistic/)):**
   - [`logistic_baseline.py`](code/code_tong_hop/2_baseline_logistic/logistic_baseline.py): Huấn luyện Logistic Regression (one-hot + StandardScaler, thử `class_weight=None` và `balanced`) trên dữ liệu gốc và dữ liệu đã xử lý.
3. **Bước 3 — Huấn luyện lưới mô hình ([`3_huan_luyen/`](code/code_tong_hop/3_huan_luyen/)):**
   - [`core.py`](code/code_tong_hop/3_huan_luyen/core.py) & [`grid.py`](code/code_tong_hop/3_huan_luyen/grid.py): Quét từng siêu tham số + tìm kiếm ngẫu nhiên cho **394 cấu hình** thuộc 12 họ mô hình cây (`DecisionTree`, `RandomForest`, `ExtraTrees`, `Bagging`, `AdaBoost`, `GradientBoosting`, `HistGradientBoosting`, `XGBoost`, `XGBoost-RF`, `LightGBM`, `LightGBM-RF`, `CatBoost`), tính ~25 chỉ số đánh giá và khoảng tin cậy bootstrap 95%.
   - [`extras.py`](code/code_tong_hop/3_huan_luyen/extras.py): Bổ sung `LogisticRegression`, 3 cấu hình `Voting` và 2 cấu hình `Stacking`, nâng tổng quy mô khảo sát lên **401 cấu hình** trên **15 họ mô hình**.
   - [`orchestrator.py`](code/code_tong_hop/3_huan_luyen/orchestrator.py) & [`kernel_main.py`](code/code_tong_hop/3_huan_luyen/kernel_main.py): Hỗ trợ đẩy và theo dõi job tự động trên Kaggle (cấu hình mẫu tại [`accounts.example.json`](code/code_tong_hop/3_huan_luyen/accounts.example.json)).
4. **Bước 4 — Kaggle Notebooks ([`4_kaggle_notebooks/`](code/code_tong_hop/4_kaggle_notebooks/)):**
   - [`build_notebooks.py`](code/code_tong_hop/4_kaggle_notebooks/build_notebooks.py) sinh 14 notebook huấn luyện (`train01`..`train14`) và `summary` trong [`dot2_notebooks/`](code/code_tong_hop/4_kaggle_notebooks/dot2_notebooks/) để chạy **118 cấu hình** nặng nhất trên Kaggle.
5. **Bước 5 — Tổng hợp & Phân tích ([`5_phan_tich/`](code/code_tong_hop/5_phan_tich/)):**
   - [`analyze.py`](code/code_tong_hop/5_phan_tich/analyze.py) & [`merge_analyze.py`](code/code_tong_hop/5_phan_tich/merge_analyze.py): Gộp kết quả local và Kaggle, vẽ biểu đồ so sánh, xuất `Ket_qua_mo_hinh.xlsx`, `TOM_TAT.md` và `submission_*.csv`.
6. **Bước 6 — Báo cáo Thống kê ([`6_bao_cao/`](code/code_tong_hop/6_bao_cao/)):**
   - [`build_pdf2.py`](code/code_tong_hop/6_bao_cao/build_pdf2.py), [`build_xlsx2.py`](code/code_tong_hop/6_bao_cao/build_xlsx2.py), [`sweeps.py`](code/code_tong_hop/6_bao_cao/sweeps.py): Xuất báo cáo thống kê 96 trang (PDF) và 35 sheet (Excel) phân tích tác động của từng siêu tham số.

---

## 📊 Tóm tắt Kết quả Chính

### A. Kết quả trên Lưới 401 Cấu hình (`code/code_tong_hop/`, 48 đặc trưng)
*(Theo [`reports/sieu_tham_so.docx`](reports/sieu_tham_so.docx))*

| Nhóm / Họ mô hình | Cấu hình tiêu biểu | PR-AUC (Valid) | Ghi chú |
|---|---|---:|---|
| **Ensemble (Stacking)** | `STACK_001` | **0.5207** | ROC-AUC = 0.9458; ghép `LGB_008`, `XGB_009`, `HGB_014` với meta `LogisticRegression` (`cv=3`) |
| **Ensemble (Voting)** | `VOTE_001` | **0.5206** | Soft voting từ `LGB_008`, `XGB_009`, `CAT_006` |
| **LightGBM** | `LGB_008` | **0.5200** | Mô hình đơn lẻ tốt nhất (`num_leaves=3`) |
| **XGBoost** | `XGB_054` | **0.5192** | Dẫn đầu họ XGBoost (trong 60 cấu hình XGBoost) |
| **HistGradientBoosting** | `HGB_014` | **0.5173** | `max_depth=2`, `native_cat=True` |
| **CatBoost** | `CAT_006` | **0.5152** | Cây đối xứng `depth=2` |
| **GradientBoosting** | `GB_023` | **0.5115** | `loss="exponential"` |
| **LogisticRegression (Baseline)** | `LR_001` | **0.5011** | ROC-AUC = 0.9409, Gap = 0.001 |
| **AdaBoost** | `ADA_008` | **0.4981** | `base_max_depth=2`, `learning_rate=1.0` |
| **Bagging** | `BAG_026` | **0.4842** | Giảm phương sai nhưng hạn chế giảm bias |
| **DecisionTree** | `DT_025` | **0.4450** | ROC-AUC = 0.9255, Gap = 0.018 |

### B. Kết quả Benchmark 22 Cấu hình CPU vs. GPU (`Benchmark_with_other_models/`)
*(Bảng Final 6 Models từ [`Báo Cáo Nghiệm Thu Đánh Giá Mô Hình`](Benchmark_with_other_models/B%C3%A1o%20C%C3%A1o%20Nghi%E1%BB%87m%20Thu%20%C4%90%C3%A1nh%20Gi%C3%A1%20M%C3%B4%20H%C3%ACnh%20%28Model%20Benchmarking%29%20-%20CS115.docx))*

| Thiết bị | Mô hình | PR-AUC | ROC-AUC | F1 | Recall@FPR1% | Overfit Gap | Train Time (s) | Latency Large (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | LightGBM | **0.5167** | **0.9450** | 0.5045 | 0.5171 | **0.0012** | 47.31 | 7,128.3 |
| CPU | XGBoost | 0.5150 | 0.9448 | 0.5023 | 0.5192 | 0.0076 | 49.19 | 4,286.0 |
| CPU | Ridge | 0.3610 | 0.9179 | 0.3960 | 0.3798 | 0.0024 | 0.25 | 8.65 |
| GPU | LightGBM | **0.5167** | **0.9450** | 0.5045 | 0.5171 | **0.0012** | 17.75 | 4,549.8 |
| GPU | **XGBoost** | 0.5159 | **0.9450** | **0.5048** | **0.5201** | 0.0067 | **3.48** | **153.8** |
| GPU | Ridge | 0.3609 | 0.9176 | 0.3966 | 0.3811 | 0.0022 | **0.02** | **1.53** |

- **Deep Tabular (GPU):** FT-Transformer (`PR-AUC = 0.4991`, `Latency = 4,200.5 ms`) và TabularResNet (`PR-AUC = 0.4990`, `Latency = 765.9 ms`) xếp sau nhóm Gradient Boosting và bị **XGBoost GPU** vượt trội trên cả độ chính xác lẫn tốc độ suy luận. TabNet đạt `PR-AUC = 0.4863` (`Latency = 12,571.9 ms`).
- **Random Forest (Bagging):** Đạt `PR-AUC = 0.4819` (CPU) / `0.4804` (GPU) và gặp hiện tượng **Overfitting nghiêm trọng** (`Gap = +0.2883`).

---

## 🚀 Hướng dẫn Cài đặt & Chạy Pipeline

### 1. Chuẩn bị dữ liệu gốc từ Kaggle
Tải bộ dữ liệu từ [**`playground-series-s6e11`**](https://www.kaggle.com/competitions/playground-series-s6e11) và đặt `train.csv`, `test.csv` vào thư mục gốc dự án (hoặc thiết lập biến môi trường `CS115_ROOT` trỏ tới thư mục chứa dữ liệu):

```bash
pip install kaggle
kaggle competitions download -c playground-series-s6e11 -p .
unzip playground-series-s6e11.zip -d .
```

### 2. Cài đặt thư viện & Chạy pipeline (`code/code_tong_hop/`)

```bash
pip install -r code/code_tong_hop/requirements.txt

# Bước 1: Tiền xử lý, tạo 48 đặc trưng, sanity check & báo cáo tiền xử lý
python code/code_tong_hop/1_tien_xu_ly/preprocessing.py
python code/code_tong_hop/1_tien_xu_ly/sanity_check.py
python code/code_tong_hop/1_tien_xu_ly/make_report.py

# Bước 2: Baseline Logistic Regression
python code/code_tong_hop/2_baseline_logistic/logistic_baseline.py

# Bước 3: Huấn luyện lưới mô hình trên local (hỗ trợ chạy tiếp nếu dừng giữa chừng)
python code/code_tong_hop/3_huan_luyen/run_local.py --workers 4 --threads 1
python code/code_tong_hop/3_huan_luyen/extras.py

# Bước 4 (tùy chọn): Chạy 118 cấu hình nặng trên Kaggle -> xem code/code_tong_hop/4_kaggle_notebooks/HUONG_DAN_KAGGLE.txt

# Bước 5: Phân tích & tổng hợp kết quả
python code/code_tong_hop/5_phan_tich/analyze.py

# Bước 6: Xuất báo cáo thống kê PDF & Excel (thay <KQ> bằng thư mục kết quả bước 5)
python code/code_tong_hop/6_bao_cao/build_pdf2.py <KQ> reports/Thong_ke_ket_qua_mo_hinh.pdf --fig2 reports/hinh_sieu_tham_so --kaggle-ids code/code_tong_hop/6_bao_cao/kaggle_ids.txt
python code/code_tong_hop/6_bao_cao/build_xlsx2.py <KQ> reports/Thong_ke_mo_hinh.xlsx --kaggle-ids code/code_tong_hop/6_bao_cao/kaggle_ids.txt
```

> Xem hướng dẫn đầy đủ (bao gồm ghép output từ Kaggle bằng `merge_analyze.py` và điều phối tự động `orchestrator.py`) tại [`code/code_tong_hop/README.md`](code/code_tong_hop/README.md).
