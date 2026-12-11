# Sinh PDF thống kê kết quả các mô hình từ thư mục results của analyze.py
# Dùng: python build_pdf.py <results_dir> <out.pdf> [--total 401] [--pending pending.csv]
import sys, os, json, argparse, datetime, html
import pandas as pd, numpy as np
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, NextPageTemplate, KeepTogether, CondPageBreak)

ap = argparse.ArgumentParser()
ap.add_argument("res"); ap.add_argument("out")
ap.add_argument("--total", type=int, default=401)
ap.add_argument("--kaggle-ids", default="")  # file: mỗi dòng 1 id chạy trên Kaggle
ap.add_argument("--pending", default="")     # csv cấu hình chưa có kết quả (cột model_id, family)
a = ap.parse_args()

FD = "/usr/share/fonts/truetype/dejavu"
# [code_tong_hop] Windows không có thư mục trên -> dùng font DejaVu đi kèm matplotlib
if not os.path.exists(os.path.join(FD, "DejaVuSans.ttf")):
    import matplotlib
    FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", f"{FD}/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", f"{FD}/DejaVuSans-Bold.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")

BLUE = colors.HexColor("#1f5fa8"); INK = colors.HexColor("#222222"); GREY = colors.HexColor("#666666")
BOX = colors.HexColor("#eef3f9"); LINE = colors.HexColor("#c9d6e6"); ZEBRA = colors.HexColor("#f6f8fb")
HL = colors.HexColor("#fff4d6")

st = {
    "title": ParagraphStyle("t", fontName="DVB", fontSize=22, leading=27, textColor=BLUE, alignment=TA_CENTER),
    "sub": ParagraphStyle("s", fontName="DV", fontSize=11, leading=15, textColor=GREY, alignment=TA_CENTER),
    "meta": ParagraphStyle("m", fontName="DV", fontSize=9.5, leading=13, textColor=GREY, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=14, leading=18, textColor=BLUE, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=11, leading=14, textColor=BLUE, spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("b", fontName="DV", fontSize=9, leading=12.5, textColor=INK, spaceAfter=4),
    "bul": ParagraphStyle("bu", fontName="DV", fontSize=9, leading=12.5, textColor=INK, leftIndent=10, bulletIndent=0, spaceAfter=2),
    "box": ParagraphStyle("bx", fontName="DV", fontSize=9, leading=12.5, textColor=INK),
    "cap": ParagraphStyle("c", fontName="DV", fontSize=8, leading=10.5, textColor=GREY, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8),
    "note": ParagraphStyle("n", fontName="DV", fontSize=7.5, leading=10, textColor=GREY, spaceAfter=4),
    "th": ParagraphStyle("th", fontName="DVB", fontSize=6.4, leading=7.8, textColor=colors.white, alignment=TA_CENTER),
    "td": ParagraphStyle("td", fontName="DV", fontSize=7, leading=8.5, textColor=INK),
    "tds": ParagraphStyle("tds", fontName="DV", fontSize=6, leading=7.3, textColor=INK),
    "thl": ParagraphStyle("thl", fontName="DVB", fontSize=6.5, leading=8, textColor=colors.white, alignment=TA_CENTER),
}

def esc(s): return html.escape(str(s), quote=False)
def num(v, d=4):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "–"
    return f"{v:.{d}f}".replace(".", ",")
def sec(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "–"
    return f"{v:,.0f}".replace(",", " ") if v >= 10 else f"{v:.1f}".replace(".", ",")
def P(t, s="td"): return Paragraph(t, st[s])
def sweep_txt(r):
    if not pd.isna(r.sweep_param): return f"{r.sweep_param} = {r.sweep_value}"
    return "tìm ngẫu nhiên (random search)" if r.variant == "random" else "cấu hình gốc"

# ---------------------------------------------------------------- dữ liệu
df = pd.read_csv(os.path.join(a.res, "ket_qua_tat_ca_model.csv")).rename(columns=lambda c: c.replace(".", ""))
FIG = os.path.join(a.res, "figures")
kaggle_ids = set(open(a.kaggle_ids).read().split()) if a.kaggle_ids and os.path.exists(a.kaggle_ids) else set()
pending = pd.read_csv(a.pending) if a.pending and os.path.exists(a.pending) else pd.DataFrame(columns=["model_id", "family"])
pending = pending[~pending.model_id.isin(df.model_id)]
FAM_ORDER = ["LogisticRegression", "DecisionTree", "Bagging", "RandomForest", "ExtraTrees", "XGBoost-RF", "LightGBM-RF",
             "AdaBoost", "GradientBoosting", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost", "Voting", "Stacking"]
GROUP_ORDER = ["Baseline (tuyến tính)", "Cây đơn", "Bagging", "Bagging (rừng)", "Boosting", "Ensemble"]
fams = [f for f in FAM_ORDER if f in set(df.family)] + sorted(set(df.family) - set(FAM_ORDER))
n_done = len(df); total = max(a.total, n_done); draft = n_done < total
VALID_N, FRAUD = "139 992", "1,67%"

# ---------------------------------------------------------------- trang
PW, PH = A4; LW, LH = landscape(A4); M = 15 * mm
def footer(c, d):
    c.saveState(); w, h = c._pagesize
    c.setFont("DV", 7.5); c.setFillColor(GREY)
    c.drawString(M, 9 * mm, "CS115 · Thống kê kết quả các mô hình Trees, Forests, Bagging, Boosting" + (" · BẢN NHÁP" if draft else ""))
    c.drawRightString(w - M, 9 * mm, f"Trang {d.page}")
    c.restoreState()
doc = BaseDocTemplate(a.out, pagesize=A4, title="Thống kê kết quả các mô hình – CS115", author="CS115",
                      leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=16 * mm)
doc.addPageTemplates([
    PageTemplate("P", [Frame(M, 16 * mm, PW - 2 * M, PH - M - 16 * mm, id="fp")], onPage=footer, pagesize=A4),
    PageTemplate("L", [Frame(M, 15 * mm, LW - 2 * M, LH - M - 15 * mm, id="fl")], onPage=footer, pagesize=landscape(A4)),
])
FWP = PW - 2 * M; FWL = LW - 2 * M

def table(data, widths, head_rows=1, zebra=True, aligns=None, extra=None, small_head=False):
    t = Table(data, colWidths=widths, repeatRows=head_rows)
    s = [("BACKGROUND", (0, 0), (-1, head_rows - 1), BLUE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
         ("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTSIZE", (0, 0), (-1, -1), 7),
         ("LINEBELOW", (0, head_rows - 1), (-1, -1), 0.25, LINE),
         ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
         ("LEFTPADDING", (0, 0), (-1, -1), 2.2), ("RIGHTPADDING", (0, 0), (-1, -1), 2.2)]
    if zebra:
        for i in range(head_rows, len(data)):
            if (i - head_rows) % 2: s.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    if aligns:
        for j, al in enumerate(aligns): s.append(("ALIGN", (j, head_rows), (j, -1), al))
    if extra: s += extra
    t.setStyle(TableStyle(s)); return t

def fig(name, caption, width=FWP, maxh=None):
    p = os.path.join(FIG, name)
    if not os.path.exists(p): return []
    iw, ih = ImageReader(p).getSize(); w = width; h = w * ih / iw
    if maxh and h > maxh: h = maxh; w = h * iw / ih
    return [KeepTogether([Image(p, width=w, height=h), Paragraph(caption, st["cap"])])]

story = []
# ---------------------------------------------------------------- bìa + tóm tắt
best_roc = df.loc[df.roc_auc.idxmax()]; best_pr = df.loc[df.pr_auc.idxmax()]
lr = df[df.family == "LogisticRegression"].sort_values("roc_auc", ascending=False)
lr_roc = lr.roc_auc.iloc[0] if len(lr) else np.nan; lr_pr = lr.pr_auc.iloc[0] if len(lr) else np.nan
non_lr = df[df.family != "LogisticRegression"]
beat_lr = int((non_lr.roc_auc > lr_roc).sum()) if len(lr) else 0
grp = df.groupby("group")
def gstat(g, col, fn): return fn(df[df.group == g][col]) if (df.group == g).any() else np.nan

story += [Spacer(1, 40 * mm), P("THỐNG KÊ KẾT QUẢ CÁC MÔ HÌNH", "title"), Spacer(1, 3 * mm),
          P("Trees, Forests, Bagging, Boosting cho bài toán phát hiện giao dịch thẻ gian lận", "sub"), Spacer(1, 8 * mm),
          P("Môn học: Toán cho Khoa học Máy tính (CS115)", "meta"),
          P(f"Ngày {datetime.date.today().strftime('%d/%m/%Y')}", "meta"), Spacer(1, 10 * mm)]
status = (f"<b>Bản nháp.</b> Đã có kết quả <b>{n_done}/{total}</b> cấu hình. {len(pending)} cấu hình còn lại "
          f"({', '.join(sorted(set(pending.family))) or 'đang chạy'}) đang chạy trên Kaggle; bản cuối sẽ cập nhật đủ {total} cấu hình."
          if draft else f"Đã có kết quả đủ <b>{n_done}/{total}</b> cấu hình trong lưới siêu tham số.")
summ = (f"<b>Tóm tắt.</b> {status} Có <b>{len(fams)}</b> họ mô hình (kể cả Logistic Regression làm baseline và 2 cách ghép "
        f"Voting/Stacking). Mọi chỉ số tính trên tập valid ({VALID_N} giao dịch, {FRAUD} gian lận; chia 80/20 phân tầng, seed 42). "
        f"Tốt nhất theo ROC-AUC là <b>{best_roc.family}</b> ({best_roc.model_id}, {num(best_roc.roc_auc)}); theo PR-AUC là "
        f"<b>{best_pr.family}</b> ({best_pr.model_id}, {num(best_pr.pr_auc)}). Baseline Logistic Regression đạt ROC-AUC "
        f"{num(lr_roc)}, PR-AUC {num(lr_pr)}; chỉ {beat_lr}/{len(non_lr)} cấu hình cây vượt baseline về ROC-AUC. "
        f"Nhóm Boosting cho ROC-AUC tốt nhất {num(gstat('Boosting', 'roc_auc', max))} (trung vị {num(gstat('Boosting', 'roc_auc', np.median))}), "
        f"nhóm rừng (Random Forest, Extra Trees...) {num(gstat('Bagging (rừng)', 'roc_auc', max))} và cây đơn "
        f"{num(gstat('Cây đơn', 'roc_auc', max))}. Các mô hình rừng quá khớp rõ: AUC train trung bình "
        f"{num(gstat('Bagging (rừng)', 'train_roc_auc', np.mean), 3)} so với valid {num(gstat('Bagging (rừng)', 'roc_auc', np.mean), 3)}.")
bt = Table([[P(summ, "box")]], colWidths=[FWP]); bt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BOX),
           ("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
story += [bt, Spacer(1, 8 * mm),
          P("<b>Nội dung:</b> 1. Cách đọc các chỉ số · 2. Thống kê theo họ mô hình · 3. Mô hình tốt nhất của từng họ · "
            "4. Top 25 cấu hình · 5. So sánh theo nhóm phương pháp · 6. Đồ thị so sánh · 7. Ảnh hưởng của siêu tham số · "
            "Phụ lục: bảng đầy đủ từng cấu hình (siêu tham số + chỉ số).", "body"), PageBreak()]

# ---------------------------------------------------------------- 1. chỉ số
story.append(P("1. Cách đọc các chỉ số", "h1"))
gl = [("ROC-AUC", "Xác suất mô hình chấm điểm một giao dịch gian lận cao hơn một giao dịch bình thường (chọn ngẫu nhiên). 0,5 là đoán bừa, 1 là hoàn hảo. Không phụ thuộc ngưỡng."),
      ("PR-AUC", f"Diện tích dưới đường Precision–Recall (average precision). Nhạy với lớp hiếm nên phản ánh rõ hơn khi dữ liệu mất cân bằng; đoán bừa chỉ đạt khoảng {FRAUD.replace('%', '')} %, tức 0,0167."),
      ("F1, Precision, Recall", "Tính tại ngưỡng xác suất làm F1 lớn nhất trên valid. Precision: trong các giao dịch bị báo gian lận, bao nhiêu là thật. Recall: bắt được bao nhiêu phần trăm số vụ gian lận."),
      ("Accuracy@0,5", "Độ chính xác tại ngưỡng 0,5. Luôn khoảng 98% vì 98,3% giao dịch là bình thường, nên ít ý nghĩa; chỉ để tham khảo."),
      ("MCC", "Hệ số tương quan Matthews tại ngưỡng tối ưu F1 (từ −1 đến 1), cân bằng cả 4 ô của ma trận nhầm lẫn."),
      ("Recall@FPR 1%", "Tỉ lệ gian lận bắt được khi chỉ chấp nhận 1% giao dịch bình thường bị báo nhầm."),
      ("AUC train, Gap", "AUC trên 100 000 mẫu của tập train. Gap = AUC train − AUC valid: càng lớn càng quá khớp (variance cao)."),
      ("Thời gian", "Số giây huấn luyện. Cấu hình đánh dấu * chạy trên Kaggle (4 luồng), các cấu hình còn lại chạy trên máy chủ cloud (1 luồng mỗi mô hình), nên chỉ so sánh tương đối.")]
story.append(table([[P("Chỉ số", "th"), P("Ý nghĩa", "th")]] + [[P(f"<b>{k}</b>"), P(v)] for k, v in gl],
                   [32 * mm, FWP - 32 * mm], aligns=["LEFT", "LEFT"]))

# ---------------------------------------------------------------- 2. theo họ
story.append(P("2. Thống kê theo họ mô hình", "h1"))
story.append(P("Mỗi dòng gom tất cả cấu hình siêu tham số của một họ. Cột “tốt nhất / trung vị / thấp nhất” cho thấy họ đó nhạy với siêu tham số tới đâu.", "body"))
hdr = ["Họ mô hình", "Nhóm", "Số cấu hình", "ROC-AUC tốt nhất", "ROC-AUC trung vị", "ROC-AUC thấp nhất", "PR-AUC tốt nhất",
       "F1 tốt nhất", "AUC train TB", "Gap TB", "Thời gian TB (s)"]
rows = [[P(h, "th") for h in hdr]]
for f in fams:
    d = df[df.family == f]
    rows.append([P(f), P(esc(d.group.iloc[0])), str(len(d)), num(d.roc_auc.max()), num(d.roc_auc.median()),
                 num(d.roc_auc.min()), num(d.pr_auc.max()), num(d.f1_best_threshold.max()), num(d.train_roc_auc.mean(), 3),
                 num(d.overfit_gap_auc.mean(), 3), sec(d.train_seconds.mean())])
rows.append([P("<b>Tất cả</b>"), "", str(len(df)), num(df.roc_auc.max()), num(df.roc_auc.median()), num(df.roc_auc.min()),
             num(df.pr_auc.max()), num(df.f1_best_threshold.max()), num(df.train_roc_auc.mean(), 3), num(df.overfit_gap_auc.mean(), 3),
             sec(df.train_seconds.mean())])
w = [80, 62, 30, 38, 38, 38, 38, 34, 36, 30, 38]; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["LEFT", "LEFT"] + ["CENTER"] * 9,
                   extra=[("FONTNAME", (0, len(rows) - 1), (-1, len(rows) - 1), "DVB"), ("LINEABOVE", (0, len(rows) - 1), (-1, len(rows) - 1), 0.8, BLUE)]))

# ---------------------------------------------------------------- 3. tốt nhất mỗi họ
story.append(CondPageBreak(60 * mm)); story.append(P("3. Mô hình tốt nhất của từng họ", "h1"))
story.append(P("Chọn cấu hình có PR-AUC cao nhất trong mỗi họ (PR-AUC phù hợp với dữ liệu mất cân bằng), xếp hạng theo PR-AUC.", "body"))
best = df.loc[df.groupby("family").pr_auc.idxmax()].sort_values("pr_auc", ascending=False)
hdr = ["#", "Họ mô hình", "Mã", "ROC AUC", "PR AUC", "F1", "Prec.", "Recall", "Acc @0,5", "MCC", "Recall @FPR 1%", "AUC train", "Gap", "Thời gian (s)"]
rows = [[P(h, "th") for h in hdr]]
for i, r in enumerate(best.itertuples(), 1):
    mid = r.model_id + ("*" if r.model_id in kaggle_ids else "")
    rows.append([str(i), P(r.family), P(mid, "tds"), num(r.roc_auc), num(r.pr_auc), num(r.f1_best_threshold), num(r.precision_best_threshold),
                 num(r.recall_best_threshold), num(r.accuracy_at_05), num(r.mcc_best_threshold), num(r.recall_at_fpr_1pct), num(r.train_roc_auc),
                 num(r.overfit_gap_auc, 3), sec(r.train_seconds)])
w = [14, 80, 43] + [34] * 11; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["CENTER", "LEFT", "LEFT"] + ["CENTER"] * 11, extra=[("BACKGROUND", (0, 1), (-1, 1), HL)]))
story.append(Spacer(1, 3 * mm)); story.append(P("Siêu tham số của các mô hình trên:", "h2"))
rows = [[P(h, "th") for h in ["Họ mô hình", "Mã", "Siêu tham số"]]]
for r in best.itertuples():
    rows.append([P(r.family), P(r.model_id, "tds"), P(esc(r.hyperparameters), "tds")])
story.append(table(rows, [32 * mm, 20 * mm, FWP - 52 * mm], aligns=["LEFT", "LEFT", "LEFT"]))

# ---------------------------------------------------------------- 4. top 25
story.append(PageBreak()); story.append(P("4. Top 25 cấu hình (theo PR-AUC)", "h1"))
top = df.sort_values("pr_auc", ascending=False).head(25)
hdr = ["#", "Mã", "Họ mô hình", "Tham số đang quét", "ROC AUC", "PR AUC", "F1", "Prec.", "Recall", "AUC train", "Gap", "Thời gian (s)"]
rows = [[P(h, "th") for h in hdr]]
for i, r in enumerate(top.itertuples(), 1):
    sw = sweep_txt(r)
    rows.append([str(i), P(r.model_id + ("*" if r.model_id in kaggle_ids else ""), "tds"), P(r.family), P(esc(sw), "tds"), num(r.roc_auc), num(r.pr_auc),
                 num(r.f1_best_threshold), num(r.precision_best_threshold), num(r.recall_best_threshold), num(r.train_roc_auc),
                 num(r.overfit_gap_auc, 3), sec(r.train_seconds)])
w = [14, 44, 88, 91] + [35] * 8; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["CENTER", "LEFT", "LEFT", "LEFT"] + ["CENTER"] * 8))

# ---------------------------------------------------------------- 5. theo nhóm
story.append(P("5. So sánh theo nhóm phương pháp", "h1"))
hdr = ["Nhóm", "Các họ trong nhóm", "Số cấu hình", "ROC-AUC tốt nhất", "ROC-AUC trung vị", "PR-AUC tốt nhất", "PR-AUC trung vị", "AUC train TB", "Gap TB", "Thời gian TB (s)"]
rows = [[P(h, "th") for h in hdr]]
for g in [x for x in GROUP_ORDER if x in set(df.group)] + sorted(set(df.group) - set(GROUP_ORDER)):
    d = df[df.group == g]; ff = [f for f in fams if f in set(d.family)]
    rows.append([P(f"<b>{esc(g)}</b>"), P(", ".join(ff), "tds"), str(len(d)), num(d.roc_auc.max()), num(d.roc_auc.median()),
                 num(d.pr_auc.max()), num(d.pr_auc.median()), num(d.train_roc_auc.mean(), 3), num(d.overfit_gap_auc.mean(), 3), sec(d.train_seconds.mean())])
w = [58, 110, 30, 38, 38, 38, 38, 36, 30, 38]; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["LEFT", "LEFT"] + ["CENTER"] * 8))
story += fig("11_group_compare.png", "Hình 1. So sánh theo nhóm phương pháp: cây đơn, bagging, boosting.", maxh=75 * mm)

# ---------------------------------------------------------------- 6. đồ thị
story.append(CondPageBreak(130 * mm)); story.append(P("6. Đồ thị so sánh", "h1"))
F = [("01_best_per_family.png", "Hình 2. ROC-AUC và PR-AUC trên valid của cấu hình tốt nhất mỗi họ."),
     ("02_distribution_all_configs.png", "Hình 3. Phân bố chỉ số của tất cả cấu hình theo họ (mỗi chấm là 1 mô hình)."),
     ("03_accuracy_vs_time.png", "Hình 4. Đánh đổi giữa độ chính xác và thời gian huấn luyện."),
     ("04_overfitting_train_vs_valid.png", "Hình 5. Quá khớp: AUC train so với AUC valid; điểm càng xa về phải đường chéo càng quá khớp."),
     ("06_auc_vs_n_trees.png", "Hình 6. ROC-AUC valid và khoảng cách quá khớp theo số cây (cấu hình gốc của mỗi họ)."),
     ("08_roc_pr_curves.png", "Hình 7. Đường ROC (toàn bộ và phóng to vùng FPR ≤ 5%) và đường Precision–Recall của mô hình tốt nhất mỗi họ."),
     ("10_confusion_matrices.png", "Hình 8. Ma trận nhầm lẫn trên valid tại ngưỡng tối ưu F1, mô hình tốt nhất mỗi họ."),
     ("09_feature_importance.png", "Hình 9. Độ quan trọng của biến (đã chuẩn hoá) theo mô hình tốt nhất mỗi họ."),
     ("12_prediction_correlation.png", "Hình 10. Tương quan hạng (Spearman) giữa dự đoán của các họ trên valid.")]
for n, c in F: story += fig(n, c, maxh=118 * mm)

# ---------------------------------------------------------------- 7. siêu tham số
story.append(PageBreak()); story.append(P("7. Ảnh hưởng của siêu tham số", "h1"))
story.append(P("Mỗi hình quét lần lượt một siêu tham số, các tham số khác giữ ở cấu hình gốc của họ đó. Hình 7.x cuối mục là đường học theo số cây với các giá trị khác nhau của một tham số quan trọng.", "body"))
k = 1
for f in fams:
    for n, c in [(f"05_sweep_{f}.png", f"Hình 7.{{k}}. {f}: ảnh hưởng của từng siêu tham số lên ROC-AUC valid.")]:
        if os.path.exists(os.path.join(FIG, n)): story += fig(n, c.replace("{k}", str(k)), maxh=120 * mm); k += 1
for n in sorted(x for x in os.listdir(FIG) if x.startswith("07_curve_")):
    fam, key = n[len("07_curve_"):-4].split("_", 1)
    story += fig(n, f"Hình 7.{k}. {fam}: đường học theo số cây với các giá trị {key} khác nhau.", maxh=95 * mm); k += 1

# ---------------------------------------------------------------- phụ lục
story += [NextPageTemplate("L"), PageBreak(), P("Phụ lục. Bảng đầy đủ từng cấu hình", "h1"),
          P(f"{n_done} cấu hình, nhóm theo họ mô hình, trong mỗi họ xếp theo ROC-AUC giảm dần. Dòng tô vàng là cấu hình tốt nhất (PR-AUC) của họ. "
            "Mã có dấu * là cấu hình chạy trên Kaggle. “Cây” là số cây/vòng lặp thực dùng (sau early stopping nếu có).", "body")]
hdr = ["#", "Mã", "Tham số quét = giá trị", "Siêu tham số", "ROC-AUC", "PR-AUC", "F1", "Prec.", "Recall", "Acc @0,5", "MCC", "AUC train", "Gap", "Cây", "T.gian (s)"]
w = [14, 46, 74, 240, 38, 36, 30, 30, 32, 30, 30, 36, 28, 30, 34]; w = [x * FWL / sum(w) for x in w]
best_ids = set(best.model_id)
for f in fams:
    d = df[df.family == f].sort_values("roc_auc", ascending=False)
    rows = [[P(h, "thl") for h in hdr]]; ex = []
    for i, r in enumerate(d.itertuples(), 1):
        sw = sweep_txt(r)
        nt = "–" if pd.isna(r.n_trees_used) else f"{int(r.n_trees_used)}"
        rows.append([str(i), P(r.model_id + ("*" if r.model_id in kaggle_ids else ""), "tds"), P(esc(sw), "tds"), P(esc(r.hyperparameters), "tds"),
                     num(r.roc_auc), num(r.pr_auc), num(r.f1_best_threshold, 3), num(r.precision_best_threshold, 3), num(r.recall_best_threshold, 3),
                     num(r.accuracy_at_05, 3), num(r.mcc_best_threshold, 3), num(r.train_roc_auc), num(r.overfit_gap_auc, 3), nt, sec(r.train_seconds)])
        if r.model_id in best_ids: ex.append(("BACKGROUND", (0, i), (-1, i), HL))
    story.append(CondPageBreak(40 * mm))
    story.append(P(f"{f} · {len(d)} cấu hình · ROC-AUC {num(d.roc_auc.min())}–{num(d.roc_auc.max())}", "h2"))
    t = table(rows, w, aligns=["CENTER", "LEFT", "LEFT", "LEFT"] + ["CENTER"] * 11, extra=ex)
    t.setStyle(TableStyle([("FONTSIZE", (0, 1), (-1, -1), 6.3)])); story.append(t)

if len(pending):
    story.append(P("Cấu hình chưa có kết quả (đang chạy trên Kaggle)", "h2"))
    story.append(P(", ".join(f"{r.model_id} ({r.family})" for r in pending.itertuples()), "note"))

doc.build(story)
print("OK", a.out, n_done, "cấu hình")
