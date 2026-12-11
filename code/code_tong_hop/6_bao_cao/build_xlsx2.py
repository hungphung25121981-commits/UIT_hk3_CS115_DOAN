# Sinh file Excel thống kê: tổng quan theo họ, top 25 toàn bộ, top 25 mỗi họ (siêu tham số tách cột), tất cả cấu hình
# Dùng: python build_xlsx.py <results_dir> <out.xlsx> --kaggle-ids ids.txt --total 401
import json, os, sys, argparse, datetime
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweeps as W
from openpyxl.formatting.rule import Rule, FormulaRule
from openpyxl.styles.differential import DifferentialStyle
from openpyxl.chart import BarChart, LineChart, Reference, Series
from openpyxl.chart.marker import Marker
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.marker import DataPoint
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
df = df.sort_values("pr_auc", ascending=False).reset_index(drop=True)  # thứ tự PR-AUC cho các bảng Top
FAM_IDX = {f: i for i, f in enumerate(["LogisticRegression", "DecisionTree", "Bagging", "RandomForest", "ExtraTrees", "XGBoost-RF", "LightGBM-RF",
             "AdaBoost", "GradientBoosting", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost", "Voting", "Stacking"])}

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
df_all = df.assign(_f=df.family.map(lambda f: FAM_IDX.get(f, 99)), _n=df.model_id.str.extract(r"(\d+)$")[0].astype(int)).sort_values(["_f", "_n"]).drop(columns=["_f", "_n"]).reset_index(drop=True)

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
r0a, lasta, mcola = write_table(wa, 1, df_all, info_all, [], "text", highlight_top=False)
PRL = get_column_letter(mcola["pr_auc"])
for i in range(len(df_all)):
    c = wa.cell(row=r0a + i, column=1, value=f"=RANK({PRL}{r0a + i},${PRL}${r0a}:${PRL}${lasta},0)"); c.font = F_BASE; c.number_format = "0"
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


# ---------------- dữ liệu quét siêu tham số
dfx, rawx = W.load(a.res); SW = W.build(dfx, rawx)
SUMM = {f: W.sweep_summary(dfx, f, SW, rawx) for f in fams}
F_STAR = Font(name=AR, size=10, bold=True, color="D9480F")
G_FILL = PatternFill("solid", fgColor="D3ECD8"); T_FILL = PatternFill("solid", fgColor="EEF6E2"); O_FILL = PatternFill("solid", fgColor="FDE0CC")
X_FILL = PatternFill("solid", fgColor="ECECEC"); B_FILL = PatternFill("solid", fgColor="D6E4F5")
DXF_BEST = DifferentialStyle(font=Font(bold=True, color="0B4F9C"), fill=PatternFill("solid", bgColor="D6E4F5"))
DXF_BEST_G = DifferentialStyle(font=Font(bold=True, color="17733A"), fill=PatternFill("solid", bgColor="D3ECD8"))
def top1(ws, ref, bottom=False):
    ws.conditional_formatting.add(ref, Rule(type="top10", rank=1, bottom=bottom, dxf=DXF_BEST_G if bottom else DXF_BEST))
def hdr_row(ws, r, c1, titles, kind="m", height=30):
    for j, t in enumerate(titles, c1): ws.cell(row=r, column=j, value=t)
    style_header(ws, r, c1, c1 + len(titles) - 1, kind); ws.row_dimensions[r].height = height
MK = [("pr_auc", "PR-AUC", True), ("roc_auc", "ROC-AUC", True), ("f1_best_threshold", "F1", True),
      ("recall_at_fpr_1pct", "Recall@FPR1%", True), ("overfit_gap_auc", "Gap (thấp nhất)", False)]

# ---------------- Theo chỉ số
wm = wb.create_sheet("Theo chi so", 1)
wm["A1"] = "So sánh theo chỉ số: đổi chỉ số thì họ nào, cấu hình nào đứng đầu"; wm["A1"].font = F_T
wm["A2"] = ("Mỗi ô 'Mã tốt nhất' là cấu hình tốt nhất của họ theo chính chỉ số đó. Ô xanh: trùng cấu hình chọn theo PR-AUC; ô cam: chỉ số này chọn cấu hình khác. "
            "Cột 'Giá trị' và 'Hạng' tính bằng công thức từ sheet 'Tat ca cau hinh'. Gap chỉ để tham khảo độ quá khớp, không dùng để chọn mô hình.")
wm["A2"].font = F_N
R0 = 4
wm.cell(row=R0, column=1, value="Họ mô hình")
for m, (k, t, hi) in enumerate(MK):
    c1 = 2 + 3 * m
    wm.merge_cells(start_row=R0, start_column=c1, end_row=R0, end_column=c1 + 2)
    wm.cell(row=R0, column=c1, value=t)
style_header(wm, R0, 1, 2 + 3 * len(MK), "m")
wm.cell(row=R0, column=2 + 3 * len(MK), value="Số chỉ số chọn giống PR-AUC (trên 3: ROC-AUC, F1, Recall@FPR1%)")
hdr_row(wm, R0 + 1, 1, [""] + ["Mã tốt nhất", "Giá trị", "Hạng"] * len(MK) + [""], "m", 20)
wm.merge_cells(start_row=R0, start_column=1, end_row=R0 + 1, end_column=1)
wm.merge_cells(start_row=R0, start_column=2 + 3 * len(MK), end_row=R0 + 1, end_column=2 + 3 * len(MK))
wm.column_dimensions["A"].width = 22
for j in range(2, 3 + 3 * len(MK)): wm.column_dimensions[get_column_letter(j)].width = 11
wm.column_dimensions[get_column_letter(2 + 3 * len(MK))].width = 14
fr0 = R0 + 2; fr1 = fr0 + len(fams) - 1
for i, f in enumerate(fams):
    r = fr0 + i; d = dfx[dfx.family == f]
    wm.cell(row=r, column=1, value=f).font = F_B
    for m, (k, t, hi) in enumerate(MK):
        c1 = 2 + 3 * m; L = get_column_letter(c1 + 1)
        iid = d[k].idxmax() if hi else d[k].idxmin()
        wm.cell(row=r, column=c1, value=iid).alignment = Alignment(horizontal="center")
        key = "__gap__" if k == "overfit_gap_auc" else k
        fn = "MAXIFS" if hi else "MINIFS"
        c = wm.cell(row=r, column=c1 + 1, value=f"=_xlfn.{fn}({rng(key)},{famr},$A{r})"); c.number_format = "0.0000"; c.alignment = Alignment(horizontal="center")
        c = wm.cell(row=r, column=c1 + 2, value=f"=RANK({L}{r},{L}${fr0}:{L}${fr1},{0 if hi else 1})"); c.number_format = "0"; c.alignment = Alignment(horizontal="center")
    ids = [get_column_letter(2 + 3 * m) for m in range(1, len(MK) - 1 + 1) if MK[m][2]]
    wm.cell(row=r, column=2 + 3 * len(MK), value="=" + "+".join(f"--({L}{r}=$B{r})" for L in ids)).alignment = Alignment(horizontal="center")
    for j in range(1, 3 + 3 * len(MK)): wm.cell(row=r, column=j).font = F_B if j == 1 else F_BASE
for m in range(1, len(MK)):
    L = get_column_letter(2 + 3 * m); ref = f"{L}{fr0}:{L}{fr1}"
    wm.conditional_formatting.add(ref, FormulaRule(formula=[f"{L}{fr0}=$B{fr0}"], fill=G_FILL))
    wm.conditional_formatting.add(ref, FormulaRule(formula=[f"{L}{fr0}<>$B{fr0}"], fill=O_FILL))
wm[f"B{fr0}"].fill = G_FILL
for i in range(len(fams)): wm.cell(row=fr0 + i, column=2).fill = G_FILL
for m in range(len(MK)):
    L = get_column_letter(4 + 3 * m)
    wm.conditional_formatting.add(f"{L}{fr0}:{L}{fr1}", ColorScaleRule(start_type="num", start_value=1, start_color="2F6FB3", mid_type="num", mid_value=8,
                                  mid_color="DCE8F5", end_type="num", end_value=15, end_color="FFFFFF"))
wm.freeze_panes = f"B{fr0}"
# top 10 theo từng chỉ số
T0 = fr1 + 3
wm.cell(row=T0, column=1, value="Top 10 cấu hình theo từng chỉ số (đặt cạnh nhau để thấy thứ tự thay đổi khi đổi chỉ số)").font = Font(name=AR, size=12, bold=True, color="1F5FA8")
wm.cell(row=T0 + 1, column=1, value="Hạng")
for m, (k, t, hi) in enumerate(MK):
    c1 = 2 + 3 * m
    wm.merge_cells(start_row=T0 + 1, start_column=c1, end_row=T0 + 1, end_column=c1 + 2); wm.cell(row=T0 + 1, column=c1, value=t)
style_header(wm, T0 + 1, 1, 1 + 3 * len(MK), "m")
hdr_row(wm, T0 + 2, 1, [""] + ["Mã", "Họ", "Giá trị"] * len(MK), "m", 18)
for m, (k, t, hi) in enumerate(MK):
    tp = dfx.sort_values(k, ascending=not hi).head(10)
    for r_, x in enumerate(tp.itertuples()):
        r = T0 + 3 + r_; c1 = 2 + 3 * m
        wm.cell(row=r, column=1, value=r_ + 1).alignment = Alignment(horizontal="center")
        wm.cell(row=r, column=c1, value=x.model_id); wm.cell(row=r, column=c1 + 1, value=x.family)
        c = wm.cell(row=r, column=c1 + 2, value=float(getattr(x, k))); c.number_format = "0.0000"
        for j in (c1, c1 + 1, c1 + 2): wm.cell(row=r, column=j).font = F_BASE
        if r_ % 2:
            for j in range(1, 2 + 3 * len(MK)): wm.cell(row=r, column=j).fill = PatternFill("solid", fgColor="F6F8FB")

# ---------------- Chứng minh lựa chọn siêu tham số: 1 sheet / họ
def fmtv(v):
    try:
        x = float(v); return int(x) if x.is_integer() and "." not in str(v) else x
    except (TypeError, ValueError): return str(v)

def param_block(w, r, title, labels, ids, bl, cl, note=""):
    """Bảng 1 siêu tham số + 2 biểu đồ cột (PR-AUC, ROC-AUC). Trả về dòng tiếp theo."""
    w.cell(row=r, column=1, value=title).font = Font(name=AR, size=11, bold=True, color="1F5FA8")
    if note: w.cell(row=r, column=4, value=note).font = F_N
    H = ["Giá trị", "Mã", "PR-AUC", "ROC-AUC", "F1", "Recall@FPR1%", "Gap", "AUC train", "Thời gian (s)"]
    hdr_row(w, r + 1, 1, H, "m", 30)
    r0 = r + 2
    for k_, (l, i) in enumerate(zip(labels, ids)):
        rr = r0 + k_; x = dfx.loc[i]
        txt = ("★ " if l == cl else "") + W._short(l) + (" (gốc)" if l == bl else "")
        c = w.cell(row=rr, column=1, value=txt); c.font = F_STAR if l == cl else F_BASE
        w.cell(row=rr, column=2, value=i).font = F_BASE
        for j, k in enumerate(["pr_auc", "roc_auc", "f1_best_threshold", "recall_at_fpr_1pct", "overfit_gap_auc", "train_roc_auc", "train_seconds"], 3):
            v = x[k]; c = w.cell(row=rr, column=j, value=None if pd.isna(v) else float(v))
            c.number_format = "#,##0.0" if k == "train_seconds" else "0.0000"; c.font = F_BASE; c.alignment = Alignment(horizontal="center")
    r1 = r0 + len(ids) - 1
    for j in (3, 4, 5, 6): top1(w, f"{get_column_letter(j)}{r0}:{get_column_letter(j)}{r1}")
    top1(w, f"G{r0}:G{r1}", bottom=True)
    line = sum(W._isnum(l) for l in labels) >= 3
    cats = Reference(w, min_col=1, min_row=r0, max_row=r1)
    cidx = labels.index(cl) if cl in labels else None
    pname = title.split(" ·")[0]
    groups = [([3, 5, 6], "PR-AUC, F1, Recall@FPR1%"), ([4], "ROC-AUC")] if line else [([3], "PR-AUC"), ([4], "ROC-AUC")]
    COLS = {3: "0B4F9C", 5: "00A383", 6: "6A4CE2", 4: "0B4F9C"}
    KEY = {3: "pr_auc", 4: "roc_auc", 5: "f1_best_threshold", 6: "recall_at_fpr_1pct"}
    for j, (cols_, ttl) in enumerate(groups):
        ch = LineChart() if line else BarChart()
        if not line: ch.type = "col"
        ch.title = (pname if len(cols_) > 1 else f"{pname}: {ttl}"); ch.style = 10
        ch.y_axis.title = ttl
        for col in cols_:
            sr = Series(Reference(w, min_col=col, min_row=r0, max_row=r1), title_from_data=False, title=H[col - 1])
            ch.series.append(sr)
            if line:
                sr.graphicalProperties.line.solidFill = COLS[col]; sr.graphicalProperties.line.width = 28000 if col in (3, 4) else 16000
                sr.marker.symbol = "circle"; sr.marker.size = 5
                sr.marker.graphicalProperties.solidFill = COLS[col]; sr.marker.graphicalProperties.line.solidFill = COLS[col]; sr.smooth = False
                if cidx is not None:
                    pt = DataPoint(idx=cidx); pt.marker = Marker(symbol="star" if col in (3, 4) else "diamond", size=11 if col in (3, 4) else 8)
                    pt.marker.graphicalProperties.solidFill = "D9480F"; pt.marker.graphicalProperties.line.solidFill = "D9480F"
                    sr.dPt.append(pt)
            else:
                sr.graphicalProperties.solidFill = "A9C1E0"; sr.graphicalProperties.line.noFill = True
                vals_ = [dfx.at[i, KEY[col]] for i in ids]; b = W.best_idx(vals_, True)
                if b is not None:
                    pt = DataPoint(idx=b); pt.graphicalProperties.solidFill = "0B4F9C"; pt.graphicalProperties.line.noFill = True; sr.dPt.append(pt)
        ch.set_categories(cats)
        vals = [dfx.at[i, KEY[col]] for col in cols_ for i in ids]
        lo, hi_ = float(np.nanmin(vals)), float(np.nanmax(vals)); pad = max(hi_ - lo, 0.002) * 0.15
        ch.y_axis.scaling.min = round(max(0, lo - pad), 3); ch.y_axis.scaling.max = round(hi_ + pad, 3)
        ch.y_axis.number_format = "0.000"; ch.y_axis.delete = False; ch.x_axis.delete = False
        ch.x_axis.title = f"giá trị {pname}" if line else None
        if line and len(cols_) > 1: ch.legend.position = "b"
        else: ch.legend = None
        if not line:
            ch.dataLabels = DataLabelList(); ch.dataLabels.showVal = True; ch.dataLabels.numFmt = "0.000"
            ch.dataLabels.showCatName = False; ch.dataLabels.showSerName = False; ch.dataLabels.showLegendKey = False; ch.dataLabels.showPercent = False
        ch.height = 9.0 if line else 6.8; ch.width = 13 if line else 11.5
        w.add_chart(ch, f"{get_column_letter(11 + 9 * j)}{r}")
    return max(r1 + 3, r + 20)

VB = {"best": G_FILL, "tie": T_FILL, "worse": O_FILL, "off": X_FILL}
pos = wb.sheetnames.index("Top 25 toan bo") + 1
for f in fams:
    s_ = SW[f]; c = s_["chosen"]; cr = dfx.loc[c]; rows_s = SUMM[f]; imp = W.important_params(dfx, f, SW, rawx)
    w = wb.create_sheet(("TS " + f)[:31], pos); pos += 1
    w["A1"] = f"{f}: chứng minh lựa chọn siêu tham số (cấu hình chọn {c})"; w["A1"].font = F_T
    cc = {"best": 0, "tie": 0, "worse": 0, "off": 0}
    for r in rows_s: cc[r["vcode"]] += 1
    hw = W.ci_hw(dfx, s_["ids"])
    w["A2"] = (f"{c}: PR-AUC {cr.pr_auc:.4f}, ROC-AUC {cr.roc_auc:.4f}, F1 {cr.f1_best_threshold:.4f}, Recall@FPR1% {cr.recall_at_fpr_1pct:.4f}, Gap {cr.overfit_gap_auc:.4f}"
               f" · cao nhất trong {len(s_['ids'])} cấu hình của họ. Trong {len(rows_s)} siêu tham số đã quét: giá trị chọn tốt nhất ở {cc['best']}, "
               f"ngang tốt nhất ở {cc['tie']} (chênh PR-AUC < sai số ±{hw:.3f}), kém rõ ở {cc['worse']}, ngoài lưới quét {cc['off']}.")
    w["A2"].font = F_B
    w["A3"] = f"Siêu tham số của {c}: {cr.hyperparameters}"; w["A3"].font = F_N
    w["A4"] = ("Ô xanh ở các cột 'tốt nhất theo ...' = trùng giá trị chọn; ô cam = chỉ số đó chọn giá trị khác. ★ = giá trị trong cấu hình chọn. "
               "▲ quan trọng = tham số làm PR-AUC thay đổi nhiều nhất, được vẽ biểu đồ đường (chỉ số theo giá trị tham số) ở phần chi tiết bên dưới, xếp lên đầu.")
    w["A4"].font = F_N
    H = ["Siêu tham số", "Các giá trị đã thử", "Gốc", "★ Giá trị chọn", "Tốt nhất theo PR-AUC", "theo ROC-AUC", "theo F1", "theo Recall@FPR1%",
         "Gap thấp nhất", "PR-AUC max − min", "Ảnh hưởng", "Kết luận cho giá trị chọn", "Quét với (khác gốc)"]
    hdr_row(w, 6, 1, H, "m", 32)
    widths = [22, 34, 10, 14, 15, 15, 15, 15, 15, 12, 10, 30, 30]
    for j, wd in enumerate(widths, 1): w.column_dimensions[get_column_letter(j)].width = wd
    for i, r in enumerate(rows_s):
        rr = 7 + i
        vals = [r["param"] + ("  ▲ quan trọng" if r["param"] in imp else ""), ", ".join(("★" if v == r["chosen"] else "") + W._short(v) for v in r["values"]), W._short(r["base"]), W._short(r["chosen"])]
        for j, v in enumerate(vals, 1):
            cl_ = w.cell(row=rr, column=j, value=v); cl_.font = F_B if j in (1, 4) else F_BASE
            cl_.alignment = Alignment(wrap_text=True, vertical="center", horizontal="left" if j <= 2 else "center")
        for j, (k, t, hi) in enumerate(W.METRICS, 5):
            bl_, bv = r[k]
            cl_ = w.cell(row=rr, column=j, value=f"{W._short(bl_)} ({bv:.4f})"); cl_.font = F_BASE
            cl_.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); cl_.fill = B_FILL if bl_ == r["chosen"] else O_FILL
        cl_ = w.cell(row=rr, column=10, value=float(r["spread"])); cl_.number_format = "0.0000"; cl_.alignment = Alignment(horizontal="center", vertical="center")
        w.cell(row=rr, column=11, value=r["effect"]).alignment = Alignment(horizontal="center", vertical="center")
        cl_ = w.cell(row=rr, column=12, value=r["verdict"]); cl_.fill = VB[r["vcode"]]; cl_.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        w.cell(row=rr, column=13, value=r["ctx"]).font = F_N
        w.row_dimensions[rr].height = 30
    w.freeze_panes = "B7"
    r = 7 + len(rows_s) + 2
    w.cell(row=r, column=1, value="Chi tiết từng siêu tham số: bảng + biểu đồ đường chỉ số theo giá trị tham số (tham số dạng phân loại dùng biểu đồ cột)").font = Font(name=AR, size=12, bold=True, color="1F5FA8"); r += 2
    order = sorted(s_["sweeps"], key=lambda t: imp.index(t[0]) if t[0] in imp else len(imp))
    for p, bval, pts in order:
        labels = [v for v, _ in pts]; ids = [i for _, i in pts]; ctx = s_.get("ctx", {}).get(p, "")
        r = param_block(w, r, f"{p} · {len(pts)} giá trị" + ("  ▲ quan trọng" if p in imp else ""), labels, ids, W.base_label(s_, pts), W.chosen_label(s_, p, pts, rawx),
                        f"quét với {ctx}" if ctx else "")
    if s_["variants"] and s_["base"]:
        labels = ["gốc"] + [f"{p}={v}" for p, v, _ in s_["variants"]]; ids = [s_["base"]] + [i for _, _, i in s_["variants"]]
        cl = next((l for l, i in zip(labels, ids) if i == c), None)
        r = param_block(w, r, "Biến thể khác (so với cấu hình gốc)", labels, ids, "gốc", cl)
    if s_["random"]:
        rd = dfx.loc[s_["random"]].sort_values("pr_auc", ascending=False)
        w.cell(row=r, column=1, value=f"Tìm ngẫu nhiên · {len(rd)} cấu hình (xếp theo PR-AUC)").font = Font(name=AR, size=11, bold=True, color="1F5FA8")
        hdr_row(w, r + 1, 1, ["Mã", "Siêu tham số", "PR-AUC", "ROC-AUC", "F1", "Recall@FPR1%", "Gap", "AUC train", "Thời gian (s)"], "m", 30)
        for k_, x in enumerate(rd.itertuples()):
            rr = r + 2 + k_
            w.cell(row=rr, column=1, value=x.model_id).font = F_STAR if x.model_id == c else F_BASE
            w.cell(row=rr, column=2, value=x.hyperparameters).font = F_BASE
            for j, k in enumerate(["pr_auc", "roc_auc", "f1_best_threshold", "recall_at_fpr_1pct", "overfit_gap_auc", "train_roc_auc", "train_seconds"], 3):
                cl_ = w.cell(row=rr, column=j, value=float(getattr(x, k))); cl_.number_format = "#,##0.0" if k == "train_seconds" else "0.0000"
                cl_.font = F_BASE; cl_.alignment = Alignment(horizontal="center")
        r1 = r + 1 + len(rd)
        for j in (3, 4, 5, 6): top1(w, f"{get_column_letter(j)}{r + 2}:{get_column_letter(j)}{r1}")
        top1(w, f"G{r + 2}:G{r1}", bottom=True)

# ---------------- mục lục có liên kết trên Tổng quan
IR = rt + 5
ws.cell(row=IR, column=1, value="Mục lục các sheet").font = Font(name=AR, size=12, bold=True, color="1F5FA8")
desc = {"Tong quan": "Tổng quan theo họ (công thức)", "Theo chi so": "Họ / cấu hình tốt nhất theo từng chỉ số + top 10 mỗi chỉ số",
        "Top 25 toan bo": "25 cấu hình tốt nhất toàn bộ (PR-AUC)", "Tat ca cau hinh": "Toàn bộ cấu hình, xếp theo họ → dãy quét",
        "Giai thich": "Giải thích các cột"}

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
for k_, n in enumerate(wb.sheetnames):
    if n == "Tong quan": continue
    d_ = desc.get(n) or (f"Chứng minh lựa chọn siêu tham số của {n[3:]} (bảng + biểu đồ)" if n.startswith("TS ") else f"Top 25 của {n[6:]} (siêu tham số tách cột)")
    c = ws.cell(row=IR + k_, column=1, value=n); c.hyperlink = f"#'{n}'!A1"; c.font = Font(name=AR, size=10, color="0563C1", underline="single")
    ws.cell(row=IR + k_, column=2, value=d_).font = F_BASE
wb.save(a.out)
print("OK", a.out, wb.sheetnames)
