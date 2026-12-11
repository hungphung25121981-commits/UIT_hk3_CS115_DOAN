# Sinh file Excel thống kê: tổng quan theo họ, top 25 toàn bộ, top 25 mỗi họ (siêu tham số tách cột), tất cả cấu hình
# Dùng: python build_xlsx.py <results_dir> <out.xlsx> --kaggle-ids ids.txt --total 401
import json, os, argparse, datetime
import pandas as pd, numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.comments import Comment

ap = argparse.ArgumentParser()
ap.add_argument("res"); ap.add_argument("out")
ap.add_argument("--kaggle-ids", default=""); ap.add_argument("--total", type=int, default=401)
a = ap.parse_args()

df = pd.read_csv(os.path.join(a.res, "ket_qua_tat_ca_model.csv"))
raw = {}
for l in open(os.path.join(a.res, "all_results.jsonl"), encoding="utf-8"):
    if l.strip():
        r = json.loads(l); raw[r["id"]] = r
kaggle = set(open(a.kaggle_ids).read().split()) if a.kaggle_ids and os.path.exists(a.kaggle_ids) else set()
for c in ["valid_roc_auc_lo", "valid_roc_auc_hi", "valid_pr_auc_lo", "valid_pr_auc_hi"]:
    df[c] = df.model_id.map(lambda i: raw.get(i, {}).get(c))
df["noi_chay"] = df.model_id.map(lambda i: "Kaggle" if i in kaggle else "Cloud")
df["sweep_txt"] = [("tìm ngẫu nhiên" if v == "random" else ("ensemble" if v == "ensemble" else "cấu hình gốc")) if pd.isna(p) else p
                   for p, v in zip(df.sweep_param, df.variant)]
df["sweep_val"] = ["" if pd.isna(x) else str(x) for x in df.sweep_value]
df = df.sort_values("pr_auc", ascending=False).reset_index(drop=True)

def params_of(i):
    p = raw.get(i, {}).get("params") or {}
    return {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else ("None" if v is None else v)) for k, v in p.items()}

FAM_ORDER = ["LogisticRegression", "DecisionTree", "Bagging", "RandomForest", "ExtraTrees", "XGBoost-RF", "LightGBM-RF",
             "AdaBoost", "GradientBoosting", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost", "Voting", "Stacking"]
fams = [f for f in FAM_ORDER if f in set(df.family)] + sorted(set(df.family) - set(FAM_ORDER))

# (cột trong df, tiêu đề, định dạng, độ rộng)
METRICS = [("roc_auc", "ROC-AUC", "0.0000", 9), ("valid_roc_auc_lo", "ROC-AUC CI 2,5%", "0.0000", 9), ("valid_roc_auc_hi", "ROC-AUC CI 97,5%", "0.0000", 9),
           ("pr_auc", "PR-AUC", "0.0000", 9), ("valid_pr_auc_lo", "PR-AUC CI 2,5%", "0.0000", 9), ("valid_pr_auc_hi", "PR-AUC CI 97,5%", "0.0000", 9),
           ("f1_best_threshold", "F1 (ngưỡng tối ưu)", "0.0000", 9), ("precision_best_threshold", "Precision (ngưỡng tối ưu)", "0.0000", 10),
           ("recall_best_threshold", "Recall (ngưỡng tối ưu)", "0.0000", 9), ("best_threshold", "Ngưỡng tối ưu F1", "0.000", 9),
           ("mcc_best_threshold", "MCC (ngưỡng tối ưu)", "0.0000", 9), ("balanced_acc_best_threshold", "Balanced accuracy (ngưỡng tối ưu)", "0.0000", 10),
           ("accuracy_at_0.5", "Accuracy @0,5", "0.0000", 9), ("f1_at_0.5", "F1 @0,5", "0.0000", 8), ("precision_at_0.5", "Precision @0,5", "0.0000", 9),
           ("recall_at_0.5", "Recall @0,5", "0.0000", 8), ("recall_at_fpr_1pct", "Recall @FPR 1%", "0.0000", 9),
           ("log_loss", "Log loss", "0.0000", 8), ("brier", "Brier", "0.0000", 8), ("train_roc_auc", "AUC train", "0.0000", 9),
           ("__gap__", "Gap = AUC train − ROC-AUC", "0.0000", 10), ("n_trees_used", "Số cây / vòng dùng", "#,##0", 9),
           ("train_seconds", "Thời gian train (s)", "#,##0.0", 10), ("predict_seconds_valid", "Thời gian dự đoán valid (s)", "#,##0.00", 10),
           ("noi_chay", "Nơi chạy", "@", 8)]

AR = "Arial"
F_BASE = Font(name=AR, size=10); F_B = Font(name=AR, size=10, bold=True); F_H = Font(name=AR, size=10, bold=True, color="FFFFFF")
F_T = Font(name=AR, size=14, bold=True, color="1F5FA8"); F_N = Font(name=AR, size=9, italic=True, color="666666")
FILL = {"info": PatternFill("solid", fgColor="44546A"), "hp": PatternFill("solid", fgColor="2E7D32"), "m": PatternFill("solid", fgColor="1F5FA8")}
FILL_G = {"info": PatternFill("solid", fgColor="D6DCE4"), "hp": PatternFill("solid", fgColor="D8EFD9"), "m": PatternFill("solid", fgColor="D9E5F4")}
HL = PatternFill("solid", fgColor="FFF2CC"); THIN = Side(style="thin", color="C9D6E6")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

def style_header(ws, row, c1, c2, kind):
    for c in range(c1, c2 + 1):
        cell = ws.cell(row=row, column=c); cell.font = F_H; cell.fill = FILL[kind]; cell.alignment = CENTER
        cell.border = Border(bottom=THIN)

def group_row(ws, row, spans):
    for (c1, c2, label, kind) in spans:
        if c2 > c1: ws.merge_cells(start_row=row, start_column=c1, end_row=row, end_column=c2)
        cell = ws.cell(row=row, column=c1, value=label); cell.font = F_B; cell.alignment = CENTER
        for c in range(c1, c2 + 1): ws.cell(row=row, column=c).fill = FILL_G[kind]

def write_table(ws, start_row, d, info_cols, hp_cols, hp_mode, highlight_top=True):
    """info_cols: [(title, fn(row)->value, width, fmt)]; hp_mode: 'cols' (tách cột) hoặc 'text'."""
    hdr_row = start_row + 1
    col = 1; spans = []
    titles = [(t, w, f) for t, _, w, f in info_cols]
    n_info = len(titles)
    hp_titles = hp_cols if hp_mode == "cols" else ["Siêu tham số"]
    spans.append((1, n_info, "THÔNG TIN MÔ HÌNH", "info"))
    spans.append((n_info + 1, n_info + len(hp_titles), "SIÊU THAM SỐ", "hp"))
    m1 = n_info + len(hp_titles) + 1
    spans.append((m1, m1 + len(METRICS) - 1, "KẾT QUẢ ĐẦU RA (trên tập valid, trừ AUC train)", "m"))
    group_row(ws, start_row, spans)
    for j, (t, w, f) in enumerate(titles, 1):
        ws.cell(row=hdr_row, column=j, value=t); ws.column_dimensions[get_column_letter(j)].width = w
    style_header(ws, hdr_row, 1, n_info, "info")
    for j, t in enumerate(hp_titles, n_info + 1):
        ws.cell(row=hdr_row, column=j, value=t)
        ws.column_dimensions[get_column_letter(j)].width = 60 if hp_mode == "text" else max(10, min(18, len(str(t)) + 3))
    style_header(ws, hdr_row, n_info + 1, n_info + len(hp_titles), "hp")
    mcol = {}
    for j, (k, t, f, w) in enumerate(METRICS, m1):
        ws.cell(row=hdr_row, column=j, value=t); ws.column_dimensions[get_column_letter(j)].width = w; mcol[k] = j
    style_header(ws, hdr_row, m1, m1 + len(METRICS) - 1, "m")
    ws.row_dimensions[hdr_row].height = 42
    r0 = hdr_row + 1
    for i, row in enumerate(d.itertuples(index=False), 0):
        rr = r0 + i; rd = row._asdict() if hasattr(row, "_asdict") else dict(row)
        for j, (t, fn, w, f) in enumerate(info_cols, 1):
            c = ws.cell(row=rr, column=j, value=fn(rd)); c.font = F_BASE
            if f: c.number_format = f
        p = params_of(rd["model_id"])
        if hp_mode == "cols":
            for j, k in enumerate(hp_cols, n_info + 1):
                v = p.get(k, ""); c = ws.cell(row=rr, column=j, value=v); c.font = F_BASE; c.alignment = Alignment(horizontal="center")
        else:
            c = ws.cell(row=rr, column=n_info + 1, value=", ".join(f"{k}={v}" for k, v in p.items())); c.font = F_BASE
            c.alignment = Alignment(wrap_text=False)
        for k, t, f, w in METRICS:
            j = mcol[k]
            if k == "__gap__":
                v = f"={get_column_letter(mcol['train_roc_auc'])}{rr}-{get_column_letter(mcol['roc_auc'])}{rr}"
            else:
                v = df_val(rd, k)
            c = ws.cell(row=rr, column=j, value=v); c.font = F_BASE; c.number_format = f; c.alignment = Alignment(horizontal="center")
        if highlight_top and i == 0:
            for j in range(1, m1 + len(METRICS)): ws.cell(row=rr, column=j).fill = HL
    last = r0 + len(d) - 1
    if len(d):
        for k in ("roc_auc", "pr_auc", "f1_best_threshold"):
            L = get_column_letter(mcol[k])
            ws.conditional_formatting.add(f"{L}{r0}:{L}{last}", ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile",
                                          mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B"))
        ws.auto_filter.ref = f"A{hdr_row}:{get_column_letter(m1 + len(METRICS) - 1)}{last}"
    ws.freeze_panes = ws.cell(row=r0, column=3)
    return r0, last, mcol

def df_val(rd, k):
    key = k.replace(".", "_") if k not in rd else k
    v = rd.get(k, rd.get(key))
    if v is None: return None
    if isinstance(v, float) and np.isnan(v): return None
    return v.item() if hasattr(v, "item") else v

# itertuples không giữ tên cột có dấu chấm -> đổi tên tạm để dùng _asdict
ren = {c: c.replace(".", "_") for c in df.columns if "." in c}
METRICS = [(ren.get(k, k), t, f, w) for k, t, f, w in METRICS]
df = df.rename(columns=ren)

wb = Workbook()
n_done = len(df); total = max(a.total, n_done)
status = (f"Đã có kết quả {n_done}/{total} cấu hình; {total - n_done} cấu hình còn lại đang chạy trên Kaggle, bản cuối sẽ cập nhật đủ."
          if n_done < total else f"Đủ {n_done}/{total} cấu hình.")

# ---------------- Tổng quan (công thức tham chiếu sheet 'Tat ca cau hinh')
ws = wb.active; ws.title = "Tong quan"
ws["A1"] = "CS115 · Thống kê kết quả các mô hình Trees, Forests, Bagging, Boosting"; ws["A1"].font = F_T
ws["A2"] = f"Phát hiện giao dịch thẻ gian lận · tập valid 139 992 giao dịch (1,67% gian lận), chia 80/20 phân tầng seed 42 · {status} · Cập nhật {datetime.date.today():%d/%m/%Y}"
ws["A2"].font = F_N
ws["A3"] = "Các cột số liệu tính bằng công thức từ sheet 'Tat ca cau hinh'. Xếp hạng trong các sheet Top 25 theo PR-AUC (phù hợp dữ liệu mất cân bằng). Sheet 'Giai thich' giải thích từng chỉ số."
ws["A3"].font = F_N

# ---------------- Tất cả cấu hình (tạo trước để biết vị trí cột)
wa = wb.create_sheet("Tat ca cau hinh")
info_all = [("Hạng (PR-AUC)", lambda r: None, 8, "0"), ("Mã", lambda r: r["model_id"], 12, None), ("Họ mô hình", lambda r: r["family"], 20, None),
            ("Nhóm", lambda r: r["group"], 16, None), ("Tham số đang quét", lambda r: r["sweep_txt"], 20, None), ("Giá trị quét", lambda r: r["sweep_val"], 16, None)]
r0a, lasta, mcola = write_table(wa, 1, df, info_all, [], "text", highlight_top=False)
for i in range(len(df)): wa.cell(row=r0a + i, column=1, value=i + 1).font = F_BASE
FAMCOL = "C"; ra = f"{r0a}:{lasta}"
def rng(key): L = get_column_letter(mcola[key]); return f"'Tat ca cau hinh'!${L}${r0a}:${L}${lasta}"
famr = f"'Tat ca cau hinh'!${FAMCOL}${r0a}:${FAMCOL}${lasta}"

hdr = ["Họ mô hình", "Nhóm", "Số cấu hình", "ROC-AUC tốt nhất", "ROC-AUC trung bình", "ROC-AUC thấp nhất", "PR-AUC tốt nhất", "PR-AUC trung bình",
       "F1 tốt nhất", "Recall@FPR1% tốt nhất", "AUC train TB", "Gap TB", "Thời gian train TB (s)", "Mã tốt nhất (PR-AUC)", "Siêu tham số của mã tốt nhất"]
HR = 5
for j, t in enumerate(hdr, 1): ws.cell(row=HR, column=j, value=t)
style_header(ws, HR, 1, len(hdr), "m"); ws.row_dimensions[HR].height = 36
widths = [22, 18, 10, 11, 11, 11, 11, 11, 10, 11, 10, 9, 12, 14, 90]
for j, w in enumerate(widths, 1): ws.column_dimensions[get_column_letter(j)].width = w
for i, f in enumerate(fams):
    r = HR + 1 + i; d = df[df.family == f]; b = d.iloc[0]
    ws.cell(row=r, column=1, value=f).font = F_B
    ws.cell(row=r, column=2, value=b["group"])
    A = f"$A{r}"
    vals = [f"=COUNTIF({famr},{A})", f"=_xlfn.MAXIFS({rng('roc_auc')},{famr},{A})", f"=AVERAGEIFS({rng('roc_auc')},{famr},{A})",
            f"=_xlfn.MINIFS({rng('roc_auc')},{famr},{A})", f"=_xlfn.MAXIFS({rng('pr_auc')},{famr},{A})", f"=AVERAGEIFS({rng('pr_auc')},{famr},{A})",
            f"=_xlfn.MAXIFS({rng('f1_best_threshold')},{famr},{A})", f"=_xlfn.MAXIFS({rng('recall_at_fpr_1pct')},{famr},{A})",
            f"=AVERAGEIFS({rng('train_roc_auc')},{famr},{A})", f"=AVERAGEIFS({rng('__gap__')},{famr},{A})", f"=AVERAGEIFS({rng('train_seconds')},{famr},{A})"]
    fmts = ["0", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "#,##0.0"]
    for j, (v, fm) in enumerate(zip(vals, fmts), 3):
        c = ws.cell(row=r, column=j, value=v); c.number_format = fm; c.alignment = Alignment(horizontal="center")
    ws.cell(row=r, column=14, value=b["model_id"]).alignment = Alignment(horizontal="center")
    ws.cell(row=r, column=15, value=", ".join(f"{k}={v}" for k, v in params_of(b["model_id"]).items()))
    for j in range(1, len(hdr) + 1):
        ws.cell(row=r, column=j).font = F_B if j == 1 else F_BASE
        if i % 2: ws.cell(row=r, column=j).fill = PatternFill("solid", fgColor="F6F8FB")
rt = HR + 1 + len(fams)
ws.cell(row=rt, column=1, value="Tất cả").font = F_B
allr = lambda k: rng(k)
tot = [f"=COUNTA({famr})", f"=MAX({allr('roc_auc')})", f"=AVERAGE({allr('roc_auc')})", f"=MIN({allr('roc_auc')})", f"=MAX({allr('pr_auc')})",
       f"=AVERAGE({allr('pr_auc')})", f"=MAX({allr('f1_best_threshold')})", f"=MAX({allr('recall_at_fpr_1pct')})", f"=AVERAGE({allr('train_roc_auc')})",
       f"=AVERAGE({allr('__gap__')})", f"=AVERAGE({allr('train_seconds')})"]
for j, (v, fm) in enumerate(zip(tot, fmts), 3):
    c = ws.cell(row=rt, column=j, value=v); c.number_format = fm; c.font = F_B; c.alignment = Alignment(horizontal="center")
for j in range(1, len(hdr) + 1): ws.cell(row=rt, column=j).border = Border(top=Side(style="medium", color="1F5FA8"))
L = "D"; ws.conditional_formatting.add(f"D{HR+1}:D{rt-1}", ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B"))
ws.conditional_formatting.add(f"G{HR+1}:G{rt-1}", ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B"))
ws.freeze_panes = f"B{HR+1}"
ws.cell(row=rt + 2, column=1, value="Ghi chú: 'Mã tốt nhất' và siêu tham số đi kèm lấy từ cấu hình có PR-AUC cao nhất của họ đó (giá trị cố định, không phải công thức). "
        "Thời gian: cấu hình chạy trên Kaggle (4 luồng) và trên máy chủ cloud (1 luồng/mô hình) chỉ so sánh tương đối.").font = F_N

# ---------------- Top 25 toàn bộ
wt = wb.create_sheet("Top 25 toan bo", 1)
wt["A1"] = "Top 25 cấu hình tốt nhất trong tất cả các họ (xếp theo PR-AUC)"; wt["A1"].font = F_T
info_top = [("Hạng", lambda r: None, 6, "0"), ("Mã", lambda r: r["model_id"], 12, None), ("Họ mô hình", lambda r: r["family"], 20, None),
            ("Nhóm", lambda r: r["group"], 16, None), ("Tham số đang quét", lambda r: r["sweep_txt"], 20, None), ("Giá trị quét", lambda r: r["sweep_val"], 16, None)]
top = df.head(25)
r0, last, _ = write_table(wt, 2, top, info_top, [], "text")
for i in range(len(top)): wt.cell(row=r0 + i, column=1, value=i + 1).font = F_BASE

# ---------------- Top 25 mỗi họ (siêu tham số tách cột)
pos = 2
for f in fams:
    d = df[df.family == f].head(25)
    keys = []
    for i in d.model_id:
        for k in params_of(i):
            if k not in keys: keys.append(k)
    name = ("Top25 " + f)[:31]
    w = wb.create_sheet(name, pos); pos += 1
    n_all = int((df.family == f).sum())
    w["A1"] = f"{f}: top {len(d)} cấu hình tốt nhất (theo PR-AUC) trên tổng {n_all} cấu hình của họ này"; w["A1"].font = F_T
    info_f = [("Hạng", lambda r: None, 6, "0"), ("Mã", lambda r: r["model_id"], 12, None),
              ("Tham số đang quét", lambda r: r["sweep_txt"], 20, None), ("Giá trị quét", lambda r: r["sweep_val"], 14, None)]
    r0, last, _ = write_table(w, 2, d, info_f, keys, "cols")
    for i in range(len(d)): w.cell(row=r0 + i, column=1, value=i + 1).font = F_BASE

# ---------------- Giải thích
wg = wb.create_sheet("Giai thich")
wg["A1"] = "Giải thích các cột"; wg["A1"].font = F_T
GL = [("ROC-AUC", "Xác suất mô hình chấm điểm một giao dịch gian lận cao hơn một giao dịch bình thường (chọn ngẫu nhiên). 0,5 = đoán bừa, 1 = hoàn hảo."),
      ("CI 2,5% / 97,5%", "Khoảng tin cậy 95% bằng bootstrap (100 lần lấy mẫu lại tập valid)."),
      ("PR-AUC", "Diện tích dưới đường Precision–Recall (average precision). Nhạy với lớp hiếm; đoán bừa ≈ 0,0167."),
      ("F1 / Precision / Recall / MCC / Balanced accuracy (ngưỡng tối ưu)", "Tính tại ngưỡng xác suất làm F1 lớn nhất trên valid (cột 'Ngưỡng tối ưu F1')."),
      ("... @0,5", "Tính tại ngưỡng mặc định 0,5. Accuracy luôn ≈ 98% vì 98,3% giao dịch là bình thường nên ít ý nghĩa."),
      ("Recall @FPR 1%", "Tỉ lệ gian lận bắt được khi chỉ chấp nhận 1% giao dịch bình thường bị báo nhầm."),
      ("Log loss, Brier", "Đo chất lượng xác suất dự đoán (càng nhỏ càng tốt)."),
      ("AUC train, Gap", "AUC trên 100 000 mẫu của tập train; Gap = AUC train − ROC-AUC valid, càng lớn càng quá khớp."),
      ("Số cây / vòng dùng", "Số cây (hoặc vòng boosting) thực dùng, sau early stopping nếu có."),
      ("Thời gian", "Giây huấn luyện / dự đoán. 'Nơi chạy' = Kaggle (4 luồng) hoặc Cloud (1 luồng/mô hình), chỉ so sánh tương đối."),
      ("Tham số đang quét", "Siêu tham số được thay đổi so với cấu hình gốc của họ; 'tìm ngẫu nhiên' = cấu hình lấy ngẫu nhiên trong không gian siêu tham số."),
      ("Ô siêu tham số để trống", "Cấu hình đó không đặt tham số này, tức dùng giá trị mặc định của thư viện."),
      ("Màu", "Dòng tô vàng = hạng 1 của bảng. Thang màu đỏ → xanh trên ROC-AUC, PR-AUC, F1: xanh là tốt hơn.")]
for j, t in enumerate(["Cột", "Ý nghĩa"], 1): wg.cell(row=3, column=j, value=t)
style_header(wg, 3, 1, 2, "m"); wg.column_dimensions["A"].width = 42; wg.column_dimensions["B"].width = 120
for i, (k, v) in enumerate(GL, 4):
    wg.cell(row=i, column=1, value=k).font = F_B; wg.cell(row=i, column=2, value=v).font = F_BASE

wb.move_sheet("Tat ca cau hinh", offset=len(wb.sheetnames))
wb.move_sheet("Giai thich", offset=len(wb.sheetnames))
wb.save(a.out)
print("OK", a.out, wb.sheetnames)
