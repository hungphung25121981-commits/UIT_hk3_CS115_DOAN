# Sinh PDF thống kê kết quả các mô hình, cấu trúc theo họ + theo chỉ số + chứng minh lựa chọn siêu tham số
# Dùng: python build_pdf2.py <results_dir> <out.pdf> --fig2 <thư mục hình mới> [--kaggle-ids ids.txt] [--total 401]
import sys, os, argparse, datetime, html
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sweeps as W
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, NextPageTemplate, KeepTogether, CondPageBreak)

ap = argparse.ArgumentParser()
ap.add_argument("res"); ap.add_argument("out")
ap.add_argument("--fig2", required=True)
ap.add_argument("--total", type=int, default=401)
ap.add_argument("--kaggle-ids", default="")
ap.add_argument("--no-plots", action="store_true")
a = ap.parse_args()

FD = "/usr/share/fonts/truetype/dejavu"
# [code_tong_hop] Windows không có thư mục trên -> dùng font DejaVu đi kèm matplotlib
if not os.path.exists(os.path.join(FD, "DejaVuSans.ttf")):
    import matplotlib
    FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", f"{FD}/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", f"{FD}/DejaVuSans-Bold.ttf"))
registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")

BLUE = colors.HexColor("#1f5fa8"); INK = colors.HexColor("#222222"); GREY = colors.HexColor("#666666")
BOX = colors.HexColor("#eef3f9"); LINE = colors.HexColor("#c9d6e6"); ZEBRA = colors.HexColor("#f6f8fb")
HL = colors.HexColor("#fff4d6")
OK_BG = colors.HexColor("#d3ecd8"); TIE_BG = colors.HexColor("#eef6e2"); BAD_BG = colors.HexColor("#fde0cc"); OFF_BG = colors.HexColor("#ececec")
BEST_BG = colors.HexColor("#d6e4f5"); BEST_BG_G = colors.HexColor("#d3ecd8")
STAR = "#d9480f"

st = {
    "title": ParagraphStyle("t", fontName="DVB", fontSize=22, leading=27, textColor=BLUE, alignment=TA_CENTER),
    "sub": ParagraphStyle("s", fontName="DV", fontSize=11, leading=15, textColor=GREY, alignment=TA_CENTER),
    "meta": ParagraphStyle("m", fontName="DV", fontSize=9.5, leading=13, textColor=GREY, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=14, leading=18, textColor=BLUE, spaceBefore=8, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=11.5, leading=14.5, textColor=BLUE, spaceBefore=6, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="DVB", fontSize=9, leading=11.5, textColor=INK, spaceBefore=5, spaceAfter=2),
    "body": ParagraphStyle("b", fontName="DV", fontSize=9, leading=12.5, textColor=INK, spaceAfter=4),
    "bul": ParagraphStyle("bu", fontName="DV", fontSize=9, leading=12.5, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=2),
    "box": ParagraphStyle("bx", fontName="DV", fontSize=9, leading=12.5, textColor=INK),
    "cap": ParagraphStyle("c", fontName="DV", fontSize=8, leading=10.5, textColor=GREY, alignment=TA_CENTER, spaceBefore=2, spaceAfter=6),
    "note": ParagraphStyle("n", fontName="DV", fontSize=7.5, leading=10, textColor=GREY, spaceAfter=4),
    "th": ParagraphStyle("th", fontName="DVB", fontSize=6.6, leading=8, textColor=colors.white, alignment=TA_CENTER),
    "td": ParagraphStyle("td", fontName="DV", fontSize=7, leading=8.6, textColor=INK),
    "tdc": ParagraphStyle("tdc", fontName="DV", fontSize=7, leading=8.6, textColor=INK, alignment=TA_CENTER),
    "tds": ParagraphStyle("tds", fontName="DV", fontSize=6.2, leading=7.5, textColor=INK),
    "tdsc": ParagraphStyle("tdsc", fontName="DV", fontSize=6.4, leading=7.7, textColor=INK, alignment=TA_CENTER),
}

def esc(s): return html.escape(str(s), quote=False)
def num(v, d=4):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "–"
    return f"{v:.{d}f}".replace(".", ",")
def lab(s):  # nhãn giá trị siêu tham số: dấu phẩy thập phân kiểu Việt
    s = str(s)
    try: float(s); return s.replace(".", ",")
    except ValueError: return s
def sec(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "–"
    return f"{v:,.0f}".replace(",", " ") if v >= 10 else f"{v:.1f}".replace(".", ",")
def P(t, s="td"): return Paragraph(t, st[s])
def star(t): return f"<font color='{STAR}'><b>★ {esc(t)}</b></font>"

# ---------------------------------------------------------------- dữ liệu
df, raw = W.load(a.res)
S = W.build(df, raw)
FIG = os.path.join(a.res, "figures"); FIG2 = a.fig2; os.makedirs(FIG2, exist_ok=True)
kaggle_ids = set(open(a.kaggle_ids).read().split()) if a.kaggle_ids and os.path.exists(a.kaggle_ids) else set()
GROUP_ORDER = ["Baseline (tuyến tính)", "Cây đơn", "Bagging", "Bagging (rừng)", "Boosting", "Ensemble"]
fams = [f for f in W.FAM_ORDER if f in set(df.family)]
n_done = len(df); total = max(a.total, n_done)
VALID_N, FRAUD = "139 992", "1,67%"

fam_figs = {}; line_figs = {}
if not a.no_plots:
    for f in fams:
        fam_figs[f] = W.plot_family(df, f, S, raw, FIG2)
        line_figs[f] = W.plot_lines(df, f, S, raw, FIG2)
    W.plot_metric_rank(df, FIG2); W.plot_importance(df, raw, FIG2)
else:
    for f in fams:
        fam_figs[f] = sorted(os.path.join(FIG2, x) for x in os.listdir(FIG2) if x.startswith(f"S_{f}_"))
        pth = os.path.join(FIG2, f"L_{f}.png")
        line_figs[f] = (pth if os.path.exists(pth) else None, W.important_params(df, f, S, raw))
M_rank, M_val, M_id = W.metric_rank(df)
SUMM = {f: W.sweep_summary(df, f, S, raw) for f in fams}

# ---------------------------------------------------------------- trang
PW, PH = A4; LW, LH = landscape(A4); M = 15 * mm
def footer(c, d):
    c.saveState(); w, h = c._pagesize
    c.setFont("DV", 7.5); c.setFillColor(GREY)
    c.drawString(M, 9 * mm, "CS115 · Thống kê kết quả các mô hình Trees, Forests, Bagging, Boosting")
    c.drawRightString(w - M, 9 * mm, f"Trang {d.page}")
    c.restoreState()
doc = BaseDocTemplate(a.out, pagesize=A4, title="Thống kê kết quả các mô hình – CS115", author="CS115",
                      leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=16 * mm)
doc.addPageTemplates([
    PageTemplate("P", [Frame(M, 16 * mm, PW - 2 * M, PH - M - 16 * mm, id="fp")], onPage=footer, pagesize=A4),
    PageTemplate("L", [Frame(M, 14 * mm, LW - 2 * M, LH - 12 * mm - 14 * mm, id="fl")], onPage=footer, pagesize=landscape(A4)),
])
FWP = PW - 2 * M; FWL = LW - 2 * M

def table(data, widths, head_rows=1, zebra=True, aligns=None, extra=None, fs=7):
    t = Table(data, colWidths=widths, repeatRows=head_rows)
    s = [("BACKGROUND", (0, 0), (-1, head_rows - 1), BLUE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
         ("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTSIZE", (0, 0), (-1, -1), fs),
         ("LINEBELOW", (0, head_rows - 1), (-1, -1), 0.25, LINE),
         ("TOPPADDING", (0, 0), (-1, -1), 2.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
         ("LEFTPADDING", (0, 0), (-1, -1), 2.2), ("RIGHTPADDING", (0, 0), (-1, -1), 2.2)]
    if zebra:
        for i in range(head_rows, len(data)):
            if (i - head_rows) % 2: s.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    if aligns:
        for j, al in enumerate(aligns): s.append(("ALIGN", (j, head_rows), (j, -1), al))
    if extra: s += extra
    t.setStyle(TableStyle(s)); return t

def fig(path, caption, width, maxh=None):
    if not os.path.exists(path): return []
    iw, ih = ImageReader(path).getSize(); w = width; h = w * ih / iw
    if maxh and h > maxh: h = maxh; w = h * iw / ih
    return [KeepTogether([Image(path, width=w, height=h), Paragraph(caption, st["cap"])])]

def boxed(text, width):
    bt = Table([[P(text, "box")]], colWidths=[width])
    bt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BOX), ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return bt

def mid(i): return i + ("*" if i in kaggle_ids else "")
def origin(f, i):
    r = raw[i]; s = S[f]
    if i == s["base"]: return "chính là cấu hình gốc của họ"
    if r.get("variant") == "random": return f"đến từ tìm ngẫu nhiên ({len(s['random'])} cấu hình), kết hợp nhiều giá trị cùng lúc"
    if r.get("variant") == "ensemble": return "ghép các mô hình tốt nhất của nhiều họ"
    t = r.get("tag") or ""
    if ":" in t:
        p = t.split(":", 1)[1]; v = W.fmt((r.get("xs") or {}).get(t, r.get("sweep_value")))
        return f"là cấu hình gốc đổi <b>{esc(p)} = {esc(lab(v))}</b>" + ("" if s["base"] else "")
    return "–"

story = []
# ================================================================ BÌA
best_pr = df.loc[df.pr_auc.idxmax()]; best_roc = df.loc[df.roc_auc.idxmax()]
lr = df[df.family == "LogisticRegression"]
lr_pr = lr.pr_auc.max(); lr_roc = lr.roc_auc.max()
cnt = {"best": 0, "tie": 0, "worse": 0, "off": 0}
for f in fams:
    for r in SUMM[f]: cnt[r["vcode"]] += 1
nparams = sum(cnt.values())
story += [Spacer(1, 32 * mm), P("THỐNG KÊ KẾT QUẢ CÁC MÔ HÌNH", "title"), Spacer(1, 3 * mm),
          P("Trees, Forests, Bagging, Boosting cho bài toán phát hiện giao dịch thẻ gian lận", "sub"), Spacer(1, 8 * mm),
          P("Môn học: Toán cho Khoa học Máy tính (CS115)", "meta"),
          P(f"Ngày {datetime.date.today().strftime('%d/%m/%Y')}", "meta"), Spacer(1, 9 * mm)]
summ = (f"<b>Tóm tắt.</b> Đủ <b>{n_done}/{total}</b> cấu hình của <b>{len(fams)}</b> họ mô hình (kể cả Logistic Regression làm baseline "
        f"và 2 cách ghép Voting/Stacking). Mọi chỉ số tính trên tập valid ({VALID_N} giao dịch, {FRAUD} gian lận; chia 80/20 phân tầng, seed 42). "
        f"<b>Chỉ số dùng để chọn mô hình là PR-AUC</b> vì dữ liệu rất mất cân bằng. Tốt nhất theo PR-AUC là <b>{best_pr.family}</b> "
        f"({best_pr.model_id}, {num(best_pr.pr_auc)}); theo ROC-AUC là <b>{best_roc.family}</b> ({best_roc.model_id}, {num(best_roc.roc_auc)}). "
        f"Baseline Logistic Regression đạt PR-AUC {num(lr_pr)}, ROC-AUC {num(lr_roc)}. "
        f"<br/><br/><b>Chứng minh lựa chọn siêu tham số (mục 4).</b> Với mỗi họ, cấu hình được chọn là cấu hình có PR-AUC cao nhất. "
        f"Với các siêu tham số ảnh hưởng mạnh nhất của mỗi họ, biểu đồ đường cho thấy PR-AUC, ROC-AUC, F1, Recall@FPR 1% thay đổi thế nào theo giá trị "
        f"của tham số, có đánh dấu giá trị được chọn. Trên tổng {nparams} siêu tham số đã quét, "
        f"giá trị được chọn <b>tốt nhất ở {cnt['best']}</b>, <b>ngang tốt nhất ở {cnt['tie']}</b> (chênh PR-AUC nhỏ hơn sai số bootstrap), "
        f"kém rõ ở {cnt['worse']}, và {cnt['off']} trường hợp giá trị chọn nằm ngoài lưới quét (lấy từ tìm ngẫu nhiên hoặc dùng mặc định).")
story += [boxed(summ, FWP), Spacer(1, 7 * mm),
          P("<b>Nội dung</b>", "body"),
          P("1. Cách đọc báo cáo và các chỉ số", "bul"),
          P("2. So sánh theo chỉ số: đổi chỉ số thì họ nào, cấu hình nào đứng đầu", "bul"),
          P("3. Thống kê theo họ mô hình và theo nhóm phương pháp", "bul"),
          P("4. Chứng minh lựa chọn siêu tham số trong từng họ (biểu đồ đường chỉ số theo giá trị tham số + bảng tóm tắt)", "bul"),
          P("5. Đồ thị tổng hợp (đường ROC/PR, ma trận nhầm lẫn, độ quan trọng biến...)", "bul"),
          P("Phụ lục A: biểu đồ cột cho mọi siêu tham số đã quét · Phụ lục B: bảng số liệu chi tiết theo họ → siêu tham số → từng giá trị", "bul"),
          PageBreak()]

# ================================================================ 1. CÁCH ĐỌC
story.append(P("1. Cách đọc báo cáo và các chỉ số", "h1"))
gl = [("PR-AUC (chỉ số chọn)", f"Diện tích dưới đường Precision–Recall (average precision). Nhạy với lớp hiếm nên phản ánh đúng hơn khi dữ liệu mất cân bằng; đoán bừa chỉ đạt khoảng 0,0167. Dùng để chọn cấu hình tốt nhất."),
      ("ROC-AUC", "Xác suất mô hình chấm điểm một giao dịch gian lận cao hơn một giao dịch bình thường (chọn ngẫu nhiên). 0,5 là đoán bừa, 1 là hoàn hảo."),
      ("F1, Precision, Recall", "Tính tại ngưỡng xác suất làm F1 lớn nhất trên valid. Precision: trong các giao dịch bị báo gian lận, bao nhiêu là thật. Recall: bắt được bao nhiêu phần trăm số vụ gian lận."),
      ("Recall@FPR 1%", "Tỉ lệ gian lận bắt được khi chỉ chấp nhận 1% giao dịch bình thường bị báo nhầm (gần với cách vận hành thực tế)."),
      ("Gap", "AUC train − AUC valid. Càng lớn càng quá khớp. Gap thấp không có nghĩa mô hình tốt (cây rất nông có Gap ≈ 0 nhưng AUC thấp), chỉ dùng để xem độ ổn định."),
      ("Sai số (CI 95%)", "Khoảng tin cậy bootstrap của PR-AUC và ROC-AUC trên valid. Hai giá trị chênh nhau ít hơn nửa độ rộng khoảng này (≈ ±0,02 với PR-AUC) thì coi là ngang nhau."),
      ("Thời gian", "Số giây huấn luyện. Mã có dấu * chạy trên Kaggle (4 luồng), còn lại chạy trên máy chủ cloud (1 luồng mỗi mô hình), chỉ so sánh tương đối.")]
story.append(table([[P("Chỉ số", "th"), P("Ý nghĩa", "th")]] + [[P(f"<b>{k}</b>"), P(v)] for k, v in gl],
                   [34 * mm, FWP - 34 * mm], aligns=["LEFT", "LEFT"]))
story.append(Spacer(1, 3 * mm))
story.append(P("Cách đọc biểu đồ đường (mục 4)", "h2"))
for t in ["Mỗi họ có một hình. Mỗi <b>cột</b> của hình là một siêu tham số quan trọng (tối đa 4 tham số có PR-AUC thay đổi nhiều nhất khi đổi giá trị). "
          "<b>Trục ngang</b> là các giá trị đã thử, xếp tăng dần với khoảng cách đều; <b>trục dọc</b> là chỉ số.",
          "Hàng trên vẽ 3 đường cùng thang đo: <b>PR-AUC</b> (xanh dương, đậm, là chỉ số dùng để chọn), <b>F1</b> (xanh lục) và <b>Recall@FPR 1%</b> (tím). "
          "Hàng dưới là <b>ROC-AUC</b>. Dải màu nhạt quanh đường PR-AUC/ROC-AUC là khoảng tin cậy 95%; số in đậm là giá trị cao nhất.",
          f"<font color='{STAR}'><b>Đường đứt nét cam và dấu ★</b></font> là giá trị mà cấu hình được chọn của họ đang dùng. Nếu giá trị đó không nằm trong "
          "lưới quét (lấy từ tìm ngẫu nhiên) thì đường đứt nét được đặt ở vị trí tương ứng giữa hai giá trị gần nhất.",
          "Không dùng accuracy vì luôn khoảng 98% (98,3% giao dịch là bình thường), không phân biệt được các mô hình.",
          "Mỗi dãy quét chỉ đổi một siêu tham số, các tham số khác giữ như cấu hình gốc (trừ khi tiêu đề ghi “quét với ...”). "
          "Biểu đồ cột cho <i>mọi</i> siêu tham số, kể cả tham số dạng phân loại, nằm ở Phụ lục A."]:
    story.append(Paragraph(t, st["bul"], bulletText="•"))
story.append(P("Cách đọc bảng tóm tắt của mỗi họ", "h2"))
lg = Table([[P("✓ tốt nhất", "tdc"), P("Giá trị chọn có PR-AUC cao nhất trong dãy quét.", "td")],
            [P("≈ ngang", "tdc"), P("Giá trị chọn kém giá trị tốt nhất một chút, nhưng nhỏ hơn sai số bootstrap, nên coi là ngang nhau.", "td")],
            [P("X tốt hơn", "tdc"), P("Khi xét riêng tham số này, giá trị X cho PR-AUC cao hơn rõ (vượt sai số).", "td")],
            [P("ngoài lưới", "tdc"), P("Giá trị chọn không nằm trong dãy quét (lấy từ tìm ngẫu nhiên, hoặc dùng mặc định của thư viện).", "td")],
            [P("ô xanh / ô cam", "tdc"), P("Ở các cột “tốt nhất theo ...”: ô xanh khi giá trị tốt nhất theo chỉ số đó trùng giá trị chọn, ô cam khi khác.", "td")]],
           colWidths=[28 * mm, FWP - 28 * mm])
lg.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), OK_BG), ("BACKGROUND", (0, 1), (0, 1), TIE_BG), ("BACKGROUND", (0, 2), (0, 2), BAD_BG),
                        ("BACKGROUND", (0, 3), (0, 3), OFF_BG), ("BACKGROUND", (0, 4), (0, 4), BEST_BG),
                        ("LINEBELOW", (0, 0), (-1, -1), 0.25, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
story.append(lg)

# ================================================================ 2. THEO CHỈ SỐ
story += [PageBreak(), P("2. So sánh theo chỉ số", "h1"),
          P("Phần này trả lời câu hỏi: nếu đổi chỉ số đánh giá thì họ nào và cấu hình nào đứng đầu? Mỗi ô là cấu hình tốt nhất của họ đó "
            "<i>theo chính chỉ số của cột</i>. Ô xanh: trùng với cấu hình được chọn theo PR-AUC; ô cam: chỉ số này chọn một cấu hình khác.", "body"),
          P("2.1. Cấu hình tốt nhất của mỗi họ theo từng chỉ số", "h2")]
cols = [m[1] for m in W.METRICS]
hdr = ["Họ mô hình"] + [c + (" (thấp nhất)" if c.startswith("Gap") else "") for c in cols] + ["Số chỉ số chọn giống PR-AUC"]
rows = [[P(h, "th") for h in hdr]]; ex = []
for i, f in enumerate(fams, 1):
    pick = M_id.at[f, "PR-AUC"]; row = [P(f"<b>{f}</b>")]; agree = 0
    for j, c in enumerate(cols, 1):
        iid = M_id.at[f, c]; same = iid == pick; agree += same and c in ("ROC-AUC", "F1", "Recall@FPR1%")
        row.append(P(f"{esc(iid)}<br/><b>{num(M_val.at[f, c])}</b> · #{int(M_rank.at[f, c])}", "tdsc"))
        ex.append(("BACKGROUND", (j, i), (j, i), OK_BG if same else BAD_BG))
    row.append(P(f"{agree}/3", "tdc")); rows.append(row)
w = [36] + [27] * 5 + [17]; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, zebra=False, aligns=["LEFT"] + ["CENTER"] * 6, extra=ex))
story.append(P("“#k” là hạng của họ theo chỉ số đó (1 = tốt nhất trong 15 họ). Cột cuối đếm trong 3 chỉ số chất lượng còn lại (ROC-AUC, F1, Recall@FPR 1%) có bao nhiêu chỉ số chọn đúng cấu hình như PR-AUC. "
               "Gap được đưa vào để tham khảo độ quá khớp, không dùng để chọn mô hình.", "note"))
story += fig(os.path.join(FIG2, "R_metric_rank.png"), "Hình 2.1. Thứ hạng các họ theo từng chỉ số. Màu càng đậm hạng càng cao; mỗi ô ghi hạng, giá trị và mã cấu hình tốt nhất của họ theo chỉ số đó.",
             FWP, maxh=150 * mm)

story += [CondPageBreak(120 * mm), P("2.2. Top 10 cấu hình theo từng chỉ số", "h2"),
          P("Đặt cạnh nhau để thấy thứ tự thay đổi khi đổi chỉ số. Mã in đậm là cấu hình có mặt trong top 10 của cả 4 chỉ số chất lượng "
            "(PR-AUC, ROC-AUC, F1, Recall@FPR 1%).", "body")]
tops = {}
for k, labm, hi in W.METRICS:
    tops[k] = df.sort_values(k, ascending=not hi).head(10)
core = set.intersection(*[set(tops[k].model_id) for k, _, _ in W.METRICS[:4]])
hdr = ["#"] + [l + (" (thấp nhất)" if not hi else "") for k, l, hi in W.METRICS]
rows = [[P(h, "th") for h in hdr]]
for r in range(10):
    row = [str(r + 1)]
    for k, labm, hi in W.METRICS:
        x = tops[k].iloc[r]; t = f"{x.model_id}" if x.model_id not in core else f"<b>{x.model_id}</b>"
        row.append(P(f"{t}  {num(x[k])}", "tdsc"))
    rows.append(row)
w = [8] + [34] * 5; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["CENTER"] * 6))
story.append(P("Mã cấu hình cho biết họ: LGB = LightGBM, XGB = XGBoost, HGB = HistGradientBoosting, CAT = CatBoost, GB = GradientBoosting, ADA = AdaBoost, "
               "RF = Random Forest, ET = Extra Trees, BAG = Bagging, DT = Decision Tree, LR = Logistic Regression, VOTE/STACK = ghép mô hình. "
               "Top 10 theo Gap thấp nhất chủ yếu là cây rất nông hoặc mô hình ít quá khớp, không phải mô hình tốt nhất.", "note"))

story += [CondPageBreak(110 * mm), P("2.3. Top 25 cấu hình theo PR-AUC (kèm các chỉ số khác)", "h2")]
top = df.sort_values("pr_auc", ascending=False).head(25)
rk = {k: df[k].rank(ascending=not hi, method="min") for k, _, hi in W.METRICS}
hdr = ["#", "Mã", "Họ mô hình", "Tham số đang quét", "PR-AUC", "ROC-AUC (hạng)", "F1 (hạng)", "Recall@FPR1% (hạng)", "AUC train", "Gap", "T.gian (s)"]
rows = [[P(h, "th") for h in hdr]]
for i, r in enumerate(top.itertuples(), 1):
    sw = f"{r.sweep_param} = {r.sweep_value}" if not pd.isna(r.sweep_param) else ("tìm ngẫu nhiên" if r.variant == "random" else ("ghép mô hình" if r.variant == "ensemble" else "cấu hình gốc"))
    rows.append([str(i), P(mid(r.model_id), "tds"), P(r.family, "tds"), P(esc(sw), "tds"), num(r.pr_auc),
                 f"{num(r.roc_auc)} ({int(rk['roc_auc'][r.model_id])})", f"{num(r.f1_best_threshold)} ({int(rk['f1_best_threshold'][r.model_id])})",
                 f"{num(r.recall_at_fpr_1pct)} ({int(rk['recall_at_fpr_1pct'][r.model_id])})", num(r.train_roc_auc), num(r.overfit_gap_auc, 3), sec(r.train_seconds)])
w = [10, 26, 40, 50, 20, 28, 26, 30, 20, 16, 18]; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["CENTER", "LEFT", "LEFT", "LEFT"] + ["CENTER"] * 7, fs=6.6))
story.append(P("Số trong ngoặc là hạng của cấu hình theo chỉ số đó trên toàn bộ 401 cấu hình. Mã có dấu * chạy trên Kaggle.", "note"))

# ================================================================ 3. THEO HỌ
story += [PageBreak(), P("3. Thống kê theo họ mô hình", "h1"),
          P("Mỗi dòng gom tất cả cấu hình của một họ. Khoảng cách giữa “tốt nhất” và “thấp nhất” cho thấy họ đó nhạy với siêu tham số tới đâu.", "body")]
hdr = ["Họ mô hình", "Nhóm", "Số cấu hình", "PR-AUC tốt nhất", "PR-AUC trung vị", "PR-AUC thấp nhất", "ROC-AUC tốt nhất", "F1 tốt nhất",
       "Recall@ FPR1% tốt nhất", "Gap TB", "Thời gian TB (s)"]
rows = [[P(h, "th") for h in hdr]]
for f in fams:
    d = df[df.family == f]
    rows.append([P(f"<b>{f}</b>"), P(esc(d.group.iloc[0]), "tds"), str(len(d)), num(d.pr_auc.max()), num(d.pr_auc.median()), num(d.pr_auc.min()),
                 num(d.roc_auc.max()), num(d.f1_best_threshold.max()), num(d.recall_at_fpr_1pct.max()), num(d.overfit_gap_auc.mean(), 3), sec(d.train_seconds.mean())])
rows.append([P("<b>Tất cả</b>"), "", str(len(df)), num(df.pr_auc.max()), num(df.pr_auc.median()), num(df.pr_auc.min()), num(df.roc_auc.max()),
             num(df.f1_best_threshold.max()), num(df.recall_at_fpr_1pct.max()), num(df.overfit_gap_auc.mean(), 3), sec(df.train_seconds.mean())])
w = [36, 26, 15, 18, 18, 18, 18, 16, 18, 14, 18]; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["LEFT", "LEFT"] + ["CENTER"] * 9,
                   extra=[("FONTNAME", (0, len(rows) - 1), (-1, len(rows) - 1), "DVB"), ("LINEABOVE", (0, len(rows) - 1), (-1, len(rows) - 1), 0.8, BLUE)]))

story += [Spacer(1, 3 * mm), P("Cấu hình được chọn của từng họ (PR-AUC cao nhất), xếp theo PR-AUC", "h2")]
best = df.loc[[S[f]["chosen"] for f in fams]].sort_values("pr_auc", ascending=False)
hdr = ["#", "Họ mô hình", "Mã", "PR-AUC", "ROC-AUC", "F1", "Prec.", "Recall", "MCC", "Recall@ FPR1%", "AUC train", "Gap", "T.gian (s)"]
rows = [[P(h, "th") for h in hdr]]
for i, r in enumerate(best.itertuples(), 1):
    rows.append([str(i), P(r.family, "tds"), P(mid(r.model_id), "tds"), num(r.pr_auc), num(r.roc_auc), num(r.f1_best_threshold), num(r.precision_best_threshold),
                 num(r.recall_best_threshold), num(r.mcc_best_threshold), num(r.recall_at_fpr_1pct), num(r.train_roc_auc), num(r.overfit_gap_auc, 3), sec(r.train_seconds)])
w = [9, 36, 22] + [17] * 10; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["CENTER", "LEFT", "LEFT"] + ["CENTER"] * 10, extra=[("BACKGROUND", (0, 1), (-1, 1), HL)], fs=6.8))
rows = [[P(h, "th") for h in ["Họ mô hình", "Mã", "Siêu tham số"]]]
for r in best.itertuples(): rows.append([P(r.family, "tds"), P(r.model_id, "tds"), P(esc(r.hyperparameters), "tds")])
story += [Spacer(1, 2 * mm), table(rows, [32 * mm, 20 * mm, FWP - 52 * mm], aligns=["LEFT", "LEFT", "LEFT"])]

story += [CondPageBreak(90 * mm), P("So sánh theo nhóm phương pháp", "h2")]
hdr = ["Nhóm", "Các họ trong nhóm", "Số cấu hình", "PR-AUC tốt nhất", "PR-AUC trung vị", "ROC-AUC tốt nhất", "ROC-AUC trung vị", "Gap TB", "Thời gian TB (s)"]
rows = [[P(h, "th") for h in hdr]]
for g in [x for x in GROUP_ORDER if x in set(df.group)] + sorted(set(df.group) - set(GROUP_ORDER)):
    d = df[df.group == g]; ff = [f for f in fams if f in set(d.family)]
    rows.append([P(f"<b>{esc(g)}</b>", "tds"), P(", ".join(ff), "tds"), str(len(d)), num(d.pr_auc.max()), num(d.pr_auc.median()),
                 num(d.roc_auc.max()), num(d.roc_auc.median()), num(d.overfit_gap_auc.mean(), 3), sec(d.train_seconds.mean())])
w = [30, 70, 15, 18, 18, 18, 18, 14, 18]; w = [x * FWP / sum(w) for x in w]
story.append(table(rows, w, aligns=["LEFT", "LEFT"] + ["CENTER"] * 7))
story += fig(os.path.join(FIG, "11_group_compare.png"), "Hình 3.1. So sánh theo nhóm phương pháp: cây đơn, bagging, boosting.", FWP, maxh=75 * mm)

# ================================================================ 4. CHỨNG MINH (khổ ngang)
story += [NextPageTemplate("L"), PageBreak(), P("4. Chứng minh lựa chọn siêu tham số trong từng họ", "h1"),
          P("Cách làm: mỗi họ có một <b>cấu hình gốc</b>. Từng siêu tham số được quét qua nhiều giá trị trong khi giữ các tham số khác như gốc, "
            "sau đó một số họ chạy thêm <b>tìm ngẫu nhiên</b> để thử kết hợp nhiều thay đổi cùng lúc. <b>Cấu hình được chọn</b> của họ là cấu hình có "
            "PR-AUC cao nhất trong tất cả cấu hình đã chạy. Với mỗi siêu tham số, bảng tóm tắt so sánh giá trị được chọn với giá trị tốt nhất của dãy quét "
            "theo từng chỉ số, và biểu đồ cho thấy toàn bộ các giá trị đã thử.", "body"),
          P("Tổng hợp kết quả chứng minh theo họ", "h2")]
hdr = ["Họ mô hình", "Cấu hình chọn", "PR-AUC", "Hạng 2 trong họ (PR-AUC)", "Số siêu tham số quét", "✓ tốt nhất", "≈ ngang", "kém rõ", "ngoài lưới",
       "Sai số PR-AUC (± nửa CI)", "Cấu hình chọn đến từ"]
rows = [[P(h, "th") for h in hdr]]; ex = []
for i, f in enumerate(fams, 1):
    s = S[f]; d = df.loc[s["ids"]].sort_values("pr_auc", ascending=False); c = s["chosen"]
    sec2 = f"{d.iloc[1].model_id} ({num(d.iloc[1].pr_auc)})" if len(d) > 1 else "–"
    cc = {"best": 0, "tie": 0, "worse": 0, "off": 0}
    for r in SUMM[f]: cc[r["vcode"]] += 1
    hw = W.ci_hw(df, s["ids"])
    rows.append([P(f"<b>{f}</b>"), P(mid(c), "tdc"), num(df.at[c, "pr_auc"]), P(sec2, "tdsc"), str(len(SUMM[f])), str(cc["best"]), str(cc["tie"]),
                 str(cc["worse"]), str(cc["off"]), "±" + num(hw, 3), P(origin(f, c), "tds")])
    ex += [("BACKGROUND", (5, i), (5, i), OK_BG), ("BACKGROUND", (6, i), (6, i), TIE_BG)]
    if cc["worse"]: ex.append(("BACKGROUND", (7, i), (7, i), BAD_BG))
w = [34, 20, 14, 30, 15, 13, 13, 13, 13, 18, 84]; w = [x * FWL / sum(w) for x in w]
story.append(table(rows, w, zebra=False, aligns=["LEFT", "CENTER"] + ["CENTER"] * 8 + ["LEFT"], extra=ex))
story.append(P("“kém rõ”: có giá trị khác cho PR-AUC cao hơn vượt sai số khi xét riêng tham số đó (trong bối cảnh cấu hình gốc). Điều này không mâu thuẫn với việc "
               "cấu hình chọn tốt nhất tổng thể: các dãy quét đổi từng tham số một, còn cấu hình chọn có thể đã đổi một tham số khác mạnh hơn.", "note"))

sec_no = 1; fig_no = 1
for f in fams:
    s = S[f]; c = s["chosen"]; cr = df.loc[c]; d = df.loc[s["ids"]].sort_values("pr_auc", ascending=False)
    rows_s = SUMM[f]; hw = W.ci_hw(df, s["ids"])
    cc = {"best": 0, "tie": 0, "worse": 0, "off": 0}
    for r in rows_s: cc[r["vcode"]] += 1
    story.append(PageBreak())
    story.append(P(f"4.{sec_no}. {f}: chọn {c} (PR-AUC {num(cr.pr_auc)})", "h2"))
    dd = cr.pr_auc - d.iloc[1].pr_auc if len(d) > 1 else 0
    sec2 = ((f" Hạng 2 là {d.iloc[1].model_id} với PR-AUC {num(d.iloc[1].pr_auc)} (" + (f"kém {num(dd)}" if dd >= 5e-5 else "gần như bằng, chênh dưới 0,0001") + ").")
            if len(d) > 1 else "")
    txt = (f"<b>{c}</b> có PR-AUC {num(cr.pr_auc)}, ROC-AUC {num(cr.roc_auc)}, F1 {num(cr.f1_best_threshold)}, Recall@FPR 1% {num(cr.recall_at_fpr_1pct)}, "
           f"Gap {num(cr.overfit_gap_auc, 3)}; cao nhất trong {len(d)} cấu hình của họ.{sec2} Cấu hình này {origin(f, c)}. "
           f"Trong {len(rows_s)} siêu tham số đã quét, giá trị chọn tốt nhất ở <b>{cc['best']}</b>, ngang tốt nhất ở <b>{cc['tie']}</b> "
           f"(chênh PR-AUC nhỏ hơn sai số ±{num(hw, 3)})" + (f", kém rõ ở <b>{cc['worse']}</b>" if cc["worse"] else "") +
           (f", {cc['off']} giá trị nằm ngoài lưới quét" if cc["off"] else "") + ".")
    story.append(P(txt, "body"))
    story.append(P(f"<b>Siêu tham số của {c}:</b> {esc(cr.hyperparameters)}", "note"))
    lf, imp = line_figs.get(f, (None, []))
    if lf:
        story += fig(lf, f"Hình 4.{sec_no}. {f}: PR-AUC, F1, Recall@FPR 1% (trên) và ROC-AUC (dưới) theo giá trị của {len(imp)} siêu tham số ảnh hưởng mạnh nhất "
                         f"({', '.join(imp)}). ★ và đường đứt nét cam = giá trị trong cấu hình chọn {c}.", FWL, maxh=118 * mm)
    else:
        story.append(P("Họ này không có siêu tham số dạng số với từ 3 giá trị trở lên, nên so sánh bằng biểu đồ cột ở Phụ lục A.", "note"))
    story.append(CondPageBreak(45 * mm))
    # bảng tóm tắt
    hdr = ["Siêu tham số", "Các giá trị đã thử", "Gốc", "★ Giá trị chọn", "Tốt nhất theo PR-AUC", "theo ROC-AUC", "theo F1", "theo Recall@FPR1%",
           "Gap thấp nhất", "PR-AUC max − min", "Ảnh hưởng", "Kết luận cho giá trị chọn"]
    rows = [[P(h, "th") for h in hdr]]; ex = []
    VB = {"best": OK_BG, "tie": TIE_BG, "worse": BAD_BG, "off": OFF_BG}
    for i, r in enumerate(rows_s, 1):
        vals = ", ".join(star(lab(W._short(v))) if v == r["chosen"] else esc(lab(W._short(v))) for v in r["values"])
        pn = (f"<b>{esc(r['param'])}</b>" + (f" <font size='5.6' color='{STAR}'>▲ quan trọng</font>" if r["param"] in imp else "") +
              (f"<br/><font size='5.6' color='#666666'>quét với {esc(r['ctx'])}</font>" if r["ctx"] else ""))
        row = [P(pn, "tds"), P(vals, "tds"), P(esc(lab(W._short(r["base"]))), "tdsc"), P(f"<b>{esc(lab(W._short(r['chosen'])))}</b>", "tdsc")]
        for j, (k, l, hi) in enumerate(W.METRICS, 4):
            bl, bv = r[k]
            row.append(P(f"{esc(lab(W._short(bl)))}<br/>{num(bv, 4)}", "tdsc"))
            ex.append(("BACKGROUND", (j, i), (j, i), BEST_BG if bl == r["chosen"] else BAD_BG))
        row += [num(r["spread"]), r["effect"], P(esc(r["verdict"]), "tdsc")]
        ex.append(("BACKGROUND", (11, i), (11, i), VB[r["vcode"]]))
        rows.append(row)
    w = [30, 48, 13, 17, 20, 20, 20, 20, 18, 15, 13, 33]; w = [x * FWL / sum(w) for x in w]
    story.append(table(rows, w, zebra=False, aligns=["LEFT", "LEFT"] + ["CENTER"] * 10, extra=ex, fs=6.6))
    story.append(P("“Ảnh hưởng”: mạnh nếu PR-AUC max − min lớn hơn 2 lần sai số, vừa nếu lớn hơn 1 lần, yếu nếu nhỏ hơn (đổi tham số này gần như không làm thay đổi kết quả). "
                   "▲ quan trọng = tham số có trong biểu đồ đường ở trên.", "note"))
    # tìm ngẫu nhiên
    if s["random"]:
        rd = df.loc[s["random"]].sort_values("pr_auc", ascending=False)
        story.append(P(f"Tìm ngẫu nhiên: {len(rd)} cấu hình, 5 cấu hình tốt nhất", "h3"))
        rows = [[P(h, "th") for h in ["Mã", "Siêu tham số", "PR-AUC", "ROC-AUC", "F1", "Recall@FPR1%", "Gap"]]]; ex = []
        for i, r in enumerate(rd.head(5).itertuples(), 1):
            rows.append([P(mid(r.model_id), "tds"), P(esc(r.hyperparameters), "tds"), num(r.pr_auc), num(r.roc_auc), num(r.f1_best_threshold),
                         num(r.recall_at_fpr_1pct), num(r.overfit_gap_auc, 3)])
            if r.model_id == c: ex.append(("BACKGROUND", (0, i), (-1, i), HL))
        w = [20, 170, 16, 16, 16, 18, 14]; w = [x * FWL / sum(w) for x in w]
        story.append(table(rows, w, aligns=["LEFT", "LEFT"] + ["CENTER"] * 5, extra=ex, fs=6.6))
        bs = df.loc[[i for r in s["sweeps"] for _, i in r[2]] + [i for _, _, i in s["variants"]]].pr_auc.max()
        story.append(P(f"Tốt nhất của tìm ngẫu nhiên: PR-AUC {num(rd.pr_auc.max())}; tốt nhất của các dãy quét từng tham số: {num(bs)}.", "note"))
    sec_no += 1

# ================================================================ 5. ĐỒ THỊ TỔNG HỢP (khổ dọc)
story += [NextPageTemplate("P"), PageBreak(), P("5. Đồ thị tổng hợp", "h1")]
F = [(os.path.join(FIG, "01_best_per_family.png"), "Hình 5.1. ROC-AUC và PR-AUC trên valid của cấu hình tốt nhất mỗi họ."),
     (os.path.join(FIG, "02_distribution_all_configs.png"), "Hình 5.2. Phân bố chỉ số của tất cả cấu hình theo họ (mỗi chấm là 1 mô hình)."),
     (os.path.join(FIG, "03_accuracy_vs_time.png"), "Hình 5.3. Đánh đổi giữa độ chính xác và thời gian huấn luyện."),
     (os.path.join(FIG, "04_overfitting_train_vs_valid.png"), "Hình 5.4. Quá khớp: AUC train so với AUC valid; điểm càng xa đường chéo càng quá khớp."),
     (os.path.join(FIG, "06_auc_vs_n_trees.png"), "Hình 5.5. ROC-AUC valid và khoảng cách quá khớp theo số cây (cấu hình gốc của mỗi họ)."),
     (os.path.join(FIG, "08_roc_pr_curves.png"), "Hình 5.6. Đường ROC (toàn bộ và vùng FPR ≤ 5%) và đường Precision–Recall của mô hình tốt nhất mỗi họ."),
     (os.path.join(FIG, "10_confusion_matrices.png"), "Hình 5.7. Ma trận nhầm lẫn trên valid tại ngưỡng tối ưu F1, mô hình tốt nhất mỗi họ."),
     (os.path.join(FIG2, "R_feature_importance.png"), "Hình 5.8. Độ quan trọng của 25 biến hàng đầu theo mô hình tốt nhất mỗi họ (%, thang màu căn bậc hai để thấy rõ giá trị nhỏ)."),
     (os.path.join(FIG, "12_prediction_correlation.png"), "Hình 5.9. Tương quan hạng (Spearman) giữa dự đoán của các họ trên valid.")]
for p, cpt in F: story += fig(p, cpt, FWP, maxh=118 * mm)
curves = sorted(x for x in os.listdir(FIG) if x.startswith("07_curve_"))
if curves:
    story += [CondPageBreak(100 * mm), P("Đường học theo số cây", "h2"),
              P("ROC-AUC valid theo số cây/vòng boosting với các giá trị khác nhau của một siêu tham số quan trọng.", "body")]
    for k, n in enumerate(curves, 10):
        fam, key = n[len("07_curve_"):-4].split("_", 1)
        story += fig(os.path.join(FIG, n), f"Hình 5.{k}. {fam}: đường học theo số cây với các giá trị {key} khác nhau.", FWP, maxh=92 * mm)

# ================================================================ PHỤ LỤC A: biểu đồ cột mọi siêu tham số (khổ ngang)
story += [NextPageTemplate("L"), PageBreak(), P("Phụ lục A. Biểu đồ cột cho mọi siêu tham số đã quét", "h1"),
          P("Mỗi hàng là một siêu tham số, mỗi cột là một chỉ số (PR-AUC, ROC-AUC, F1, Recall@FPR 1%, Gap). Cột xanh đậm là giá trị tốt nhất theo chỉ số "
            "của cột đó (với Gap là cột xanh lá đậm, thấp nhất); cột viền đứt nét là cấu hình gốc; nhãn ★ cam là giá trị trong cấu hình chọn. "
            "Hàng “biến thể khác” so sánh cấu hình gốc với các thay đổi chỉ thử một lần. Trục tung được phóng to, nên đọc kèm con số và thanh sai số.", "body")]
fa = 1
for f in fams:
    for k, fn in enumerate(fam_figs.get(f, []), 1):
        story.append(CondPageBreak(60 * mm))
        story += fig(fn, f"Hình A.{fa}. {f} (phần {k}/{len(fam_figs[f])}): ★ = giá trị trong cấu hình chọn {S[f]['chosen']}.", FWL,
                     maxh=LH - 12 * mm - 14 * mm - 16 * mm)
        fa += 1

# ================================================================ PHỤ LỤC B (khổ ngang)
story += [PageBreak(), P("Phụ lục B. Số liệu chi tiết theo họ → siêu tham số → giá trị", "h1"),
          P("Mỗi bảng là một dãy quét. Ô tô màu là giá trị tốt nhất theo chỉ số của cột (xanh dương: cao nhất; xanh lá: Gap thấp nhất). "
            "“(gốc)” là cấu hình gốc, ★ là giá trị trong cấu hình chọn. Cấu hình gốc xuất hiện trong nhiều bảng vì nó là điểm chung của mọi dãy quét. "
            "Mã có dấu * chạy trên Kaggle. “Cây” là số cây/vòng thực dùng (sau early stopping nếu có).", "body")]
AH = ["Giá trị", "Mã", "PR-AUC", "CI 95% PR-AUC", "ROC-AUC", "F1", "Precision", "Recall", "Recall@ FPR1%", "AUC train", "Gap", "Cây", "T.gian (s)"]
AW = [46, 22, 17, 30, 17, 15, 17, 15, 18, 17, 15, 14, 16]; AW = [x * FWL / sum(AW) for x in AW]
ACOL = [("pr_auc", 2, True), ("roc_auc", 4, True), ("f1_best_threshold", 5, True), ("precision_best_threshold", 6, True),
        ("recall_best_threshold", 7, True), ("recall_at_fpr_1pct", 8, True), ("overfit_gap_auc", 10, False)]

def detail_table(labels, ids, bl, cl):
    rows = [[P(h, "th") for h in AH]]; ex = []
    for r_, (l, i) in enumerate(zip(labels, ids), 1):
        x = df.loc[i]
        t = (star(lab(W._short(l))) if l == cl else esc(lab(W._short(l)))) + (" <font color='#666666'>(gốc)</font>" if l == bl else "")
        ci = "–" if pd.isna(x.valid_pr_auc_lo) else f"{num(x.valid_pr_auc_lo)} – {num(x.valid_pr_auc_hi)}"
        nt = "–" if pd.isna(x.n_trees_used) else f"{int(x.n_trees_used)}"
        rows.append([P(t, "tds"), P(mid(i), "tds"), num(x.pr_auc), ci, num(x.roc_auc), num(x.f1_best_threshold), num(x.precision_best_threshold),
                     num(x.recall_best_threshold), num(x.recall_at_fpr_1pct), num(x.train_roc_auc), num(x.overfit_gap_auc, 3), nt, sec(x.train_seconds)])
    for k, j, hi in ACOL:
        b = W.best_idx([df.at[i, k] for i in ids], hi)
        if b is not None:
            ex += [("BACKGROUND", (j, b + 1), (j, b + 1), BEST_BG if hi else BEST_BG_G), ("FONTNAME", (j, b + 1), (j, b + 1), "DVB")]
    t = table(rows, AW, aligns=["LEFT", "LEFT"] + ["CENTER"] * 11, extra=ex, fs=6.4)
    return t

for f in fams:
    s = S[f]
    story.append(CondPageBreak(45 * mm))
    story.append(P(f"{f} · {len(s['ids'])} cấu hình · cấu hình chọn {s['chosen']}", "h2"))
    if s["base"]:
        story.append(P(f"<b>Cấu hình gốc {s['base']}:</b> {esc(df.at[s['base'], 'hyperparameters'])}", "note"))
    for p, bval, pts in s["sweeps"]:
        labels = [v for v, _ in pts]; ids = [i for _, i in pts]
        ctx = s.get("ctx", {}).get(p, "")
        blk = [P(f"{esc(p)} · {len(pts)} giá trị" + (f" · quét với {esc(ctx)}" if ctx else ""), "h3"),
               detail_table(labels, ids, W.base_label(s, pts), W.chosen_label(s, p, pts, raw))]
        story.append(KeepTogether(blk) if len(pts) <= 16 else blk[0]);
        if len(pts) > 16: story.append(blk[1])
    if s["variants"] and s["base"]:
        labels = ["gốc"] + [f"{p}={v}" for p, v, _ in s["variants"]]; ids = [s["base"]] + [i for _, _, i in s["variants"]]
        cl = next((l for l, i in zip(labels, ids) if i == s["chosen"]), None)
        story.append(KeepTogether([P("Biến thể khác (so với cấu hình gốc)", "h3"), detail_table(labels, ids, "gốc", cl)]))
    if s["random"]:
        rd = df.loc[s["random"]].sort_values("pr_auc", ascending=False)
        story.append(P(f"Tìm ngẫu nhiên · {len(rd)} cấu hình (xếp theo PR-AUC)", "h3"))
        rows = [[P(h, "th") for h in ["Mã", "Siêu tham số", "PR-AUC", "ROC-AUC", "F1", "Recall@FPR1%", "AUC train", "Gap", "T.gian (s)"]]]; ex = []
        for i, r in enumerate(rd.itertuples(), 1):
            rows.append([P(mid(r.model_id), "tds"), P(esc(r.hyperparameters), "tds"), num(r.pr_auc), num(r.roc_auc), num(r.f1_best_threshold),
                         num(r.recall_at_fpr_1pct), num(r.train_roc_auc), num(r.overfit_gap_auc, 3), sec(r.train_seconds)])
            if r.model_id == s["chosen"]: ex.append(("BACKGROUND", (0, i), (-1, i), HL))
        w = [20, 150, 16, 16, 15, 18, 16, 14, 16]; w = [x * FWL / sum(w) for x in w]
        story.append(table(rows, w, aligns=["LEFT", "LEFT"] + ["CENTER"] * 7, extra=ex, fs=6.4))

doc.build(story)
print("OK", a.out)
