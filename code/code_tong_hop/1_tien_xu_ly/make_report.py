"""
Sinh báo cáo PDF tiếng Việt về quá trình tiền xử lý.
Chạy sau preprocessing.py và sanity_check.py:  python make_report.py
Đầu ra: reports/Bao_cao_tien_xu_ly.pdf
"""
from pathlib import Path
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, KeepTogether, Preformatted)

# [code_tong_hop] Thư mục gốc dự án (VD: D:\CS115, nơi có train.csv và data_clean/).
# Tự dò thư mục cha gần nhất có data_clean/ hoặc train.csv; muốn chỉ định thì đặt biến môi trường CS115_ROOT.
def _tim_thu_muc_goc():
    if os.environ.get("CS115_ROOT"):
        return Path(os.environ["CS115_ROOT"]).resolve()
    for p in Path(__file__).resolve().parents:
        if (p / "data_clean").is_dir() or (p / "train.csv").is_file():
            return p
    return Path(__file__).resolve().parents[2]


ROOT = _tim_thu_muc_goc()
FIG, REP = ROOT / "figures", ROOT / "reports"
S = json.load(open(REP / "stats.json", encoding="utf-8"))
SC = json.load(open(REP / "sanity_check.json", encoding="utf-8"))

F = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("Arial", F + "arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-B", F + "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-I", F + "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "consola.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Arial", normal="Arial", bold="Arial-B", italic="Arial-I", boldItalic="Arial-B")

ACC = colors.HexColor("#1F4E79")
st = {
    "title": ParagraphStyle("t", fontName="Arial-B", fontSize=20, leading=26, alignment=TA_CENTER, textColor=ACC),
    "sub": ParagraphStyle("s", fontName="Arial", fontSize=11, leading=15, alignment=TA_CENTER, textColor=colors.grey),
    "h1": ParagraphStyle("h1", fontName="Arial-B", fontSize=15, leading=20, spaceBefore=12, spaceAfter=6, textColor=ACC),
    "h2": ParagraphStyle("h2", fontName="Arial-B", fontSize=12, leading=16, spaceBefore=8, spaceAfter=4, textColor=ACC),
    "p": ParagraphStyle("p", fontName="Arial", fontSize=10, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=5),
    "li": ParagraphStyle("li", fontName="Arial", fontSize=10, leading=14, leftIndent=14, bulletIndent=4, spaceAfter=2),
    "cap": ParagraphStyle("c", fontName="Arial-I", fontSize=8.5, leading=11, alignment=TA_CENTER,
                          textColor=colors.HexColor("#555555"), spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="Arial", fontSize=8.3, leading=10.5),
    "cellb": ParagraphStyle("cellb", fontName="Arial-B", fontSize=8.3, leading=10.5, textColor=colors.white),
    "box": ParagraphStyle("box", fontName="Arial", fontSize=9.5, leading=13.5, alignment=TA_JUSTIFY),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8, leading=10.5),
}
story = []
P = lambda t, s="p": story.append(Paragraph(t, st[s]))
H1 = lambda t: P(t, "h1")
H2 = lambda t: P(t, "h2")
def UL(items):
    for t in items:
        story.append(Paragraph(t, st["li"], bulletText="•"))
    story.append(Spacer(1, 4))
fig_no = [0]
def FIGURE(name, cap, w=16):
    fig_no[0] += 1
    from PIL import Image as PI
    iw, ih = PI.open(FIG / name).size
    img = Image(str(FIG / name), width=w * cm, height=w * cm * ih / iw)
    story.append(KeepTogether([img, Paragraph(f"Hình {fig_no[0]}. {cap}", st["cap"])]))
tab_no = [0]
def TABLE(rows, widths, cap=None, hl_col=None):
    data = [[Paragraph(str(c), st["cellb"]) for c in rows[0]]] + \
           [[Paragraph(str(c), st["cell"]) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACC),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F8")]),
        ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#BBBBBB")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    items = [t]
    if cap:
        tab_no[0] += 1
        items.append(Paragraph(f"Bảng {tab_no[0]}. {cap}", st["cap"]))
    else:
        items.append(Spacer(1, 6))
    story.append(KeepTogether(items))
def BOX(t, color="#FFF7E0", border="#E0B040"):
    tb = Table([[Paragraph(t, st["box"])]], colWidths=[16.5 * cm])
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                            ("BOX", (0, 0), (-1, -1), .8, colors.HexColor(border)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(tb); story.append(Spacer(1, 8))
def CODE(t):
    story.append(Preformatted(t, st["code"]))
    story.append(Spacer(1, 6))

pct = lambda x: f"{100*x:.2f}%"
fr = S["fraud_rate"]
n_tr, n_te = S["shape_train_raw"][0], S["shape_test_raw"][0]
auc = S["univariate_auc"]

# Hình bổ sung: kết quả sanity check (5 bộ đặc trưng × 4 mô hình)
import numpy as np
SETS = list(dict.fromkeys(r["features"] for r in SC))
labels = list(dict.fromkeys(r["model"] for r in SC))
R = {(r["features"], r["model"]): r for r in SC}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
pal = ["#C9D6E6", "#9DB7D5", "#6A93C2", "#3E6FA8", "#1F4E79"]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
x = np.arange(len(labels)); w = 0.16
for ax, key, ttl in [(axes[0], "roc_auc", "ROC-AUC trên tập valid"), (axes[1], "pr_auc", "PR-AUC trên tập valid")]:
    for k, fs in enumerate(SETS):
        vals = [R[(fs, m)][key] for m in labels]
        ax.bar(x + (k - 2) * w, vals, w, label=fs, color=pal[k])
    lo = min(r[key] for r in SC); hi = max(r[key] for r in SC)
    ax.set_ylim(lo - (hi - lo) * 0.25, hi + (hi - lo) * 0.15)
    ax.set_xticks(x, [l.replace(" (", "\n(") for l in labels], fontsize=7.5); ax.set_title(ttl)
axes[0].legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig(FIG / "09_sanity_check.png", dpi=130); plt.close()

# Hình: AUC đơn biến của đặc trưng mới
NF = S["new_feature_auc"]
best_base = max(v for k, v in auc.items() if k != "id")
gcol = {"A": "#4C78A8", "B": "#F58518", "C": "#54A24B", "D": "#B279A2"}
items = sorted(NF.items(), key=lambda kv: kv[1]["auc_valid"])
fig, ax = plt.subplots(figsize=(7.5, 7))
ax.barh([k for k, _ in items], [v["auc_valid"] for _, v in items], color=[gcol[v["group"]] for _, v in items])
ax.axvline(best_base, color="k", ls="--", lw=.8)
ax.text(best_base, -1.2, f" biến gốc tốt nhất ({best_base})", fontsize=7.5)
ax.axvline(.5, color="grey", lw=.6)
ax.set_xlim(.48, .86); ax.tick_params(labelsize=8); ax.set_xlabel("ROC-AUC đơn biến trên tập valid")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label={"A": "A: theo dòng", "B": "B: so với nhóm", "C": "C: tần suất",
                                         "D": "D: target encoding"}[g]) for g, c in gcol.items()],
          fontsize=7.5, loc="lower right")
ax.set_title("Sức phân biệt của 24 đặc trưng mới")
plt.tight_layout(); plt.savefig(FIG / "10_new_feature_auc.png", dpi=130); plt.close()

# Hình: feature importance của Random Forest (bộ đầy đủ)
IMP = json.load(open(REP / "rf_importance.json", encoding="utf-8"))
top = list(IMP.items())[:20][::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh([k for k, _ in top], [v for _, v in top],
        color=[gcol[NF[k]["group"]] if k in NF else "#BBBBBB" for k, _ in top])
ax.set_xlabel("Mean decrease in impurity"); ax.tick_params(labelsize=8)
ax.set_title("20 biến quan trọng nhất của Random Forest (màu = nhóm đặc trưng mới, xám = biến gốc)", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "11_rf_importance.png", dpi=130); plt.close()

COMMENTS = json.load(open(REP / "comments.json", encoding="utf-8"))

# ====================================================================== Trang bìa
story += [Spacer(1, 3.5 * cm)]
P("BÁO CÁO TIỀN XỬ LÝ DỮ LIỆU", "title")
P("cho các mô hình dạng cây: Decision Tree, Random Forest, Bagging, Boosting", "sub")
story.append(Spacer(1, 0.6 * cm))
P("Bài toán: Phát hiện giao dịch thẻ gian lận (biến mục tiêu <b>is_fraud</b>)", "sub")
P("Môn học: Toán cho Khoa học Máy tính (CS115)", "sub")
P("Ngày 26/11/2026", "sub")
story.append(Spacer(1, 1.5 * cm))
BOX(
    "<b>Tóm tắt.</b> Bộ dữ liệu gồm "
    f"<b>{n_tr:,}</b> giao dịch huấn luyện và <b>{n_te:,}</b> giao dịch kiểm tra, 24 đặc trưng "
    f"(13 số, 5 phân loại, 6 nhị phân). Dữ liệu <b>không có giá trị thiếu, không trùng lặp</b>, train và test "
    f"có phân phối gần như giống hệt nhau. Thách thức chính là <b>mất cân bằng nặng</b>: chỉ {pct(fr)} là gian lận "
    f"(tỉ lệ ~1:{S['scale_pos_weight']:.0f}). Các bước đã làm: bỏ cột <i>id</i>; chuyển boolean thành 0/1; mã hoá "
    "ordinal 5 biến phân loại; <b>giữ nguyên ngoại lai và không chuẩn hoá</b> (vì cây bất biến với phép biến đổi đơn "
    "điệu); <b>tạo thêm 24 đặc trưng</b> thuộc 4 nhóm (theo dòng, so với nhóm, tần suất, target encoding out-of-fold); "
    "chia train/valid 80/20 phân tầng; xử lý "
    "mất cân bằng ở bước mô hình (class_weight / scale_pos_weight, đo bằng ROC-AUC và PR-AUC) thay vì lấy mẫu lại. "
    f"Kiểm tra nhanh bằng 4 họ mô hình cây cho ROC-AUC {min(r['roc_auc'] for r in SC if r['features'] == SETS[-1]):.3f}–"
    f"{max(r['roc_auc'] for r in SC if r['features'] == SETS[-1]):.3f} trên tập valid với bộ đặc trưng đầy đủ, không có dấu hiệu rò rỉ.",
    "#EEF3F8", "#1F4E79")
story.append(PageBreak())

# ====================================================================== 1. Giới thiệu
H1("1. Bộ dữ liệu và mục tiêu")
P("Thư mục D:\\CS115 có ba tệp: <b>train.csv</b> (có nhãn), <b>test.csv</b> (không nhãn) và "
  "<b>sample_submission.csv</b> (định dạng nộp bài: cột <i>id</i> và xác suất <i>is_fraud</i>). Đây là cấu trúc của "
  "một cuộc thi dạng Kaggle, nên chỉ có một bộ dữ liệu và biến mục tiêu rõ ràng là <b>is_fraud</b> (0 = hợp lệ, "
  "1 = gian lận). Vì tệp nộp bài yêu cầu <i>xác suất</i> chứ không phải nhãn, thước đo phù hợp là <b>ROC-AUC</b> "
  "(và PR-AUC để quan sát lớp hiếm); accuracy không có ý nghĩa vì dự đoán toàn 0 đã đạt "
  f"{pct(1-fr)}.")
rows = [["Nhóm", "Số cột", "Các cột"],
        ["Số (numeric)", "13", "amount_usd, hours_since_last_txn, txn_count_last_24h, distance_from_home_km, "
         "card_age_months, customer_age, account_balance_usd, cvv_retry_count, velocity_score, time_of_day_hour, "
         "day_of_week, merchant_risk_score, prior_disputes"],
        ["Phân loại (string)", "5", "merchant_category (12 nhóm), card_type (5), auth_method (5), channel (5), device_type (8)"],
        ["Nhị phân (bool)", "6", "is_foreign_transaction, is_new_merchant, used_vpn, ip_country_mismatch, "
         "billing_shipping_mismatch, is_ai_generated_scam_attempt"],
        ["Định danh", "1", "id (0 … 999 943, liên tục giữa train và test)"],
        ["Mục tiêu", "1", "is_fraud (lưu dạng float 0.0/1.0 trong tệp gốc)"]]
TABLE(rows, [3.2, 1.5, 11.8], "Cấu trúc cột của train.csv")

# ====================================================================== 2. Chất lượng
H1("2. Kiểm tra chất lượng dữ liệu")
rows = [["Kiểm tra", "Kết quả", "Kết luận"],
        ["Giá trị thiếu (train / test)", f"{S['missing_train']} / {S['missing_test']}", "Không cần điền khuyết"],
        ["Dòng trùng lặp hoàn toàn (bỏ id)", str(S["dup_rows"]), "Không cần loại bỏ"],
        ["Cùng đặc trưng nhưng khác nhãn", str(S["dup_features_conflict"]), "Không có nhãn mâu thuẫn"],
        ["id trùng giữa train và test", str(S["id_overlap"]), "Không bị lẫn dòng"],
        ["Giá trị âm ở các cột số", "0 ở mọi cột", "Miền giá trị hợp lý"],
        ["Danh mục mới chỉ có trong test", "Không có", "Encoder học từ train là đủ (vẫn có nhánh dự phòng −1)"],
        ["Nhãn", "chỉ 0.0 và 1.0", "Ép về int8"],
        ["Bộ nhớ train (pandas)", f"{S['memory_mb_raw']} MB", "Có thể giảm bằng ép kiểu"]]
TABLE(rows, [5.5, 3.5, 7.5], "Tổng hợp kiểm tra chất lượng")
P("Một điểm bất thường về <b>tính nhất quán logic</b>: trong các giao dịch có channel = ATM, tới "
  f"<b>{S['channel_device_inconsistent_atm']:.1f}%</b> có device_type khác 'ATM Machine' (ví dụ iPhone, Mac). "
  "Bảng chéo channel × device_type gần như độc lập, chứng tỏ đây là dữ liệu <b>tổng hợp (synthetic)</b>. Vì hai cột "
  "này gần như không liên quan tới nhãn (AUC đơn biến ≈ 0,51) và việc sửa chúng không có căn cứ, ta <b>giữ nguyên</b> "
  "và ghi nhận lại.")

# ====================================================================== 3. EDA
H1("3. Phân tích khám phá (EDA)")
H2("3.1 Biến mục tiêu: mất cân bằng nặng")
FIGURE("01_target.png", "Phân phối is_fraud trên tập train.", 9.5)
P(f"Chỉ có <b>{S['n_fraud']:,}</b> giao dịch gian lận trên {n_tr:,} ({pct(fr)}), tỉ lệ âm/dương ≈ "
  f"<b>{S['scale_pos_weight']}</b>. Hệ quả: (i) phải chia dữ liệu <i>phân tầng</i> (stratify) để tập valid giữ đúng "
  "tỉ lệ; (ii) cây quyết định với tiêu chí Gini/Entropy mặc định sẽ ưu tiên lớp đa số, cần trọng số lớp hoặc dùng "
  "thước đo xếp hạng (AUC); (iii) không dùng accuracy.")

H2("3.2 Các biến số theo lớp")
FIGURE("02_numeric_by_class.png", "Mật độ của từng biến số, tách theo lớp (xanh = hợp lệ, đỏ = gian lận). "
       "amount_usd và account_balance_usd vẽ trên thang log.", 16)
P("Quan sát chính:")
UL(["<b>merchant_risk_score</b> và <b>velocity_score</b> tách lớp rõ nhất: phân phối của lớp gian lận dịch hẳn sang phải. "
    "Đáng chú ý, velocity_score = 0 có rất nhiều giao dịch hợp lệ nhưng gần như không có gian lận.",
    "<b>txn_count_last_24h</b> và <b>customer_age</b> có khác biệt vừa phải (gian lận nhiều hơn ở khách lớn tuổi và "
    "khi số giao dịch trong 24h cao). hours_since_last_txn ngắn hơn ở lớp gian lận.",
    "<b>time_of_day_hour, day_of_week, distance_from_home_km, card_age_months, account_balance_usd</b> gần như trùng "
    "nhau giữa hai lớp, tức ít thông tin. Ta vẫn giữ lại vì mô hình cây tự bỏ qua biến vô ích (không chọn để chia), "
    "và loại biến nên dựa trên tầm quan trọng sau khi huấn luyện.",
    "<b>amount_usd</b> và <b>account_balance_usd</b> lệch phải rất mạnh (skew lần lượt "
    f"{[d for d in S['describe_raw'] if d['feature']=='amount_usd'][0]['skew']:.1f} và "
    f"{[d for d in S['describe_raw'] if d['feature']=='account_balance_usd'][0]['skew']:.1f})."])

H2("3.3 Ngoại lai")
FIGURE("03_boxplots.png", "Boxplot các biến có đuôi dài, theo lớp (thang log cho hai biến tiền).", 16)
rows = [["Biến", "% ngoại lai (IQR)", "Tỉ lệ gian lận trong ngoại lai", "Tỉ lệ gian lận phần còn lại"]]
for c, v in sorted(S["outliers_iqr"].items(), key=lambda kv: -kv[1]["pct"]):
    if v["pct"] > 0:
        rows.append([c, f"{v['pct']:.2f}%", f"{v['fraud_rate_out']:.2f}%", f"{v['fraud_rate_in']:.2f}%"])
TABLE(rows, [5, 3.4, 4.2, 3.9], "Ngoại lai theo quy tắc 1,5×IQR và tỉ lệ gian lận tương ứng")
P("Bảng cho thấy ngoại lai <b>không phải là nhiễu</b> mà thường mang tín hiệu: giao dịch có merchant_risk_score cao bất "
  "thường có tỉ lệ gian lận 10%, velocity_score cao 9,3%, cvv_retry_count > 0 là 9,9% (so với ~1,6% trung bình). "
  "Không có giá trị vô lý (âm, tuổi ngoài 18–81, giờ ngoài 0–23). Vì vậy <b>không loại bỏ hay cắt (clip) ngoại lai</b>; "
  "xem lý do toán học ở mục 4.3.")

H2("3.4 Biến phân loại và biến nhị phân")
FIGURE("04_rate_categorical.png", "Tỉ lệ gian lận theo từng nhóm. Đường đứt nét = tỉ lệ trung bình 1,67%.", 16)
P("<b>merchant_category</b> (Gift Cards 7,3%, Crypto Exchange 6,5%, Gaming 5,5%) và <b>auth_method</b> "
  "(No Authentication 6,4% so với Biometric 0,5%) có sức phân biệt lớn. <b>cvv_retry_count</b> tăng vọt: 0 lần → 0,9%, "
  "1 lần → 8,8%, 2 lần → 41,7%. Ngược lại <b>card_type, channel, device_type</b> gần như phẳng quanh mức trung bình.")
FIGURE("05_rate_boolean.png", "Tỉ lệ gian lận khi mỗi cờ nhị phân bằng False/True.", 13)
P("Mọi cờ nhị phân đều làm tăng tỉ lệ gian lận khi bật: ip_country_mismatch 16,5%, is_ai_generated_scam_attempt 15,2%, "
  "billing_shipping_mismatch 13,0%, is_foreign_transaction 12,6%. Tuy nhiên các cờ này hiếm (1–15% số dòng) nên AUC "
  "đơn biến của từng cờ thấp; gợi ý <b>gộp chúng lại</b> thành một đặc trưng đếm (mục 4.6).")

H2("3.5 Tương quan và sức phân biệt đơn biến")
FIGURE("06_corr.png", "Ma trận tương quan Spearman (chỉ vẽ nửa dưới; thang màu nén căn bậc hai để thấy rõ cả tương quan nhỏ; ghi số khi |ρ| ≥ 0,05).", 14)
P("Các cặp tương quan mạnh nhất: txn_count_last_24h – velocity_score (ρ = 0,61), velocity_score – hours_since_last_txn "
  "(ρ = −0,44), ip_country_mismatch – is_foreign_transaction (0,29). Không có cặp nào gần ±1 nên không có cột dư thừa "
  "cần loại. Đa cộng tuyến vốn không làm hỏng mô hình cây (chỉ làm tầm quan trọng bị chia giữa các biến tương quan), "
  "nên ta giữ tất cả.")
FIGURE("07_univariate_auc.png", "ROC-AUC khi dùng riêng từng biến để xếp hạng (biến phân loại được thay bằng tỉ lệ "
       "gian lận của nhóm, chỉ để đo). Cột xám là id.", 11)
P(f"Không biến nào có AUC đơn biến gần 1 (cao nhất là merchant_risk_score {auc['merchant_risk_score']}), nên "
  f"<b>không có dấu hiệu rò rỉ nhãn</b> rõ ràng. Cột <b>id</b> có AUC {auc['id']} ≈ 0,5: hoàn toàn ngẫu nhiên.")

H2("3.6 So sánh train và test")
FIGURE("08_train_vs_test.png", "Phân phối train (xanh) và test (cam) của sáu biến quan trọng.", 15)
rows = [["Biến", "Trung bình train", "Trung bình test"]] + \
       [[c, f"{a:,.3f}", f"{b:,.3f}"] for c, (a, b) in S["drift_mean"].items()]
TABLE(rows, [6, 4, 4], "Trung bình các biến số trên train và test")
P("Hai tập gần như trùng khớp: không có <b>lệch phân phối (covariate shift)</b>, không có danh mục mới. Do đó một tập "
  "valid tách ngẫu nhiên (phân tầng) từ train là đại diện tốt cho test.")

# ====================================================================== 4. Các bước
story.append(PageBreak())
H1("4. Các bước tiền xử lý và lý do")
P("Toàn bộ quy trình nằm trong <b>preprocessing.py</b>, chạy lại được hoàn toàn (seed = 42). Thứ tự các bước được thiết "
  "kế để <b>không có thông tin nào từ tập valid/test rò vào lúc học</b>.")

H2("4.1 Loại bỏ cột định danh id")
P("id là số thứ tự, không mô tả giao dịch. AUC đơn biến 0,50 xác nhận nó không có quan hệ với nhãn. Nếu giữ lại, cây có "
  "thể chia theo id và học thuộc các vùng ngẫu nhiên (quá khớp), đặc biệt với cây sâu. Cột id của test được giữ riêng "
  "trong test_clean để ghép tệp nộp bài.")

H2("4.2 Giá trị thiếu")
P("Không có giá trị thiếu nên không cần điền. (Nếu có: với scikit-learn ≥ 1.3, DecisionTree/RandomForest và "
  "HistGradientBoosting xử lý trực tiếp NaN; cách khác là điền trung vị kèm một cột cờ <i>is_missing</i>, vì việc "
  "thiếu dữ liệu đôi khi chính là tín hiệu.)")

H2("4.3 Ngoại lai: giữ nguyên")
P("Một nút của cây chia theo luật <i>x[j] ≤ t</i> (biến thứ j so với ngưỡng t). Chỉ <b>thứ tự</b> của các giá trị quyết định cách phân hoạch, "
  "không phải độ lớn. Một giá trị cực lớn như amount_usd = 6 872 chỉ đơn giản rơi vào nhánh phải của ngưỡng; nó không "
  "kéo lệch ngưỡng như cách nó kéo lệch hệ số của hồi quy tuyến tính hay tâm của k-means. Hơn nữa mục 3.3 cho thấy "
  "ngoại lai chứa tín hiệu gian lận, nên cắt bỏ sẽ làm mất thông tin. Kết luận: <b>không loại, không clip, không "
  "biến đổi log</b>.")

H2("4.4 Chuẩn hoá / co giãn: không cần")
BOX("<b>Vì sao cây không cần scaling?</b> Gọi <i>g</i> là một hàm đơn điệu tăng chặt bất kỳ (ví dụ chuẩn hoá z-score "
    "<i>g(x) = (x − μ)/σ</i>, min-max, hay log). Với mọi ngưỡng <i>t</i>: <i>x ≤ t</i> khi và chỉ khi <i>g(x) ≤ g(t)</i>. Vậy tập các phân "
    "hoạch có thể tạo ra trên <i>x</i> và trên <i>g(x)</i> là <b>như nhau</b>, dẫn đến cùng độ giảm Gini/Entropy, cùng "
    "cây và cùng dự đoán. Điều này đúng cho DecisionTree, nên đúng cho mọi mô hình ghép từ cây: Bagging, Random Forest "
    "(trung bình các cây) và Gradient Boosting (tổng các cây). Ngược lại, kNN, SVM, hồi quy logistic có điều chuẩn và "
    "mạng nơ-ron <b>cần</b> scaling. Nếu sau này so sánh với các mô hình đó, hãy thêm StandardScaler riêng cho chúng "
    "(fit trên train).")

H2("4.5 Mã hoá biến phân loại và nhị phân")
UL(["<b>6 biến boolean</b> → số nguyên 0/1 (int8). Đây chỉ là đổi kiểu, không mất thông tin.",
    "<b>5 biến phân loại</b> → <b>mã hoá ordinal</b>: mỗi nhóm nhận một số nguyên, xếp theo tần suất trong train "
    "(0 = phổ biến nhất). Ánh xạ được học <b>chỉ từ train</b> và lưu vào data_clean/encoders.json; nhóm lạ ở dữ liệu "
    "mới được gán −1.",
    "<b>Vì sao ordinal thay vì one-hot?</b> Cây không giả định khoảng cách giữa các mã: với đủ độ sâu, vài lần chia liên "
    "tiếp có thể tách bất kỳ tập nhóm nào. Số nhóm nhỏ (≤ 12) nên ordinal không gây khó. One-hot sẽ tạo 35 cột thưa, "
    "làm mỗi cột riêng lẻ yếu đi, và trong Random Forest (max_features = √p) làm giảm xác suất chọn được thông tin của "
    "một biến phân loại. HistGradientBoosting còn có thể đọc trực tiếp các mã này như biến phân loại thật "
    "(tham số categorical_features), chia theo tập con nhóm tối ưu.",
    "<b>Target encoding không thay thế mã ordinal</b> mà được thêm như đặc trưng phụ ở mục 4.6, tính theo kiểu "
    "out-of-fold để tránh rò rỉ nhãn."])

H2("4.6 Tạo đặc trưng mới (feature engineering)")
P("Mỗi lần chia, cây chỉ nhìn <b>một biến</b> và một ngưỡng. Vì vậy các quan hệ dạng tổng, tích, tỉ số giữa nhiều cột, hay "
  "câu hỏi \"giá trị này có bất thường <i>so với nhóm của nó</i> không\", phải được xấp xỉ bằng nhiều lần chia hình bậc "
  "thang, tốn độ sâu và dễ quá khớp. Tạo sẵn các đại lượng đó giúp cây tìm được phép chia tốt ngay từ gốc. Mã nguồn nằm "
  "trong <b>features.py</b> (lớp FeatureBuilder có fit/transform giống scikit-learn). Ta đã thử "
  f"{len(NF) + len(S['dropped_features'])} đặc trưng, giữ <b>{len(NF)}</b>, chia làm 4 nhóm theo mức độ chúng dùng thông tin ngoài dòng hiện tại:")
UL(["<b>Nhóm A, theo dòng:</b> chỉ dùng các cột của chính giao dịch đó, nên không thể gây rò rỉ.",
    "<b>Nhóm B, so với nhóm:</b> độ lệch của một giá trị so với trung vị/trung bình của nhóm cùng loại "
    "(ví dụ số tiền so với trung vị của cùng merchant_category). Thống kê nhóm học trên <b>train</b>, không dùng nhãn.",
    "<b>Nhóm C, tần suất (frequency encoding):</b> nhóm hay tổ hợp nhóm hiếm hay phổ biến. Học trên train, không dùng nhãn.",
    "<b>Nhóm D, target encoding:</b> thay mỗi nhóm (hoặc tổ hợp 2 cột) bằng tỉ lệ gian lận của nó. Nhóm này "
    "<b>dùng nhãn</b> nên phải làm cẩn thận (xem khung bên dưới)."])
rows = [["Đặc trưng", "Nhóm", "Công thức", "AUC train", "AUC valid"]]
for k, v in sorted(NF.items(), key=lambda kv: (kv[1]["group"], -kv[1]["auc_valid"])):
    rows.append([k, v["group"], v["formula"].replace("<", "&lt;").replace(">", "&gt;"),
                 f"{v['auc_train']:.4f}", f"{v['auc_valid']:.4f}"])
TABLE(rows, [4.3, 1.1, 7.3, 1.9, 1.9],
      "24 đặc trưng mới và ROC-AUC đơn biến, max(AUC, 1−AUC); với nhóm D, AUC train là out-of-fold")
FIGURE("10_new_feature_auc.png", f"AUC đơn biến của các đặc trưng mới trên valid. Đường đứt nét là biến gốc tốt nhất "
       f"(merchant_risk_score, {best_base}).", 12)
strong = sorted([k for k, v in NF.items() if v["auc_valid"] > best_base], key=lambda k: -NF[k]["auc_valid"])
P(f"<b>{len(strong)}</b> đặc trưng mới vượt biến gốc tốt nhất khi đứng riêng: "
  + ", ".join(f"<i>{k}</i>" for k in strong) + ". Một số điểm đáng chú ý:")
nr = S["rate_n_risk_flags"]
UL([f"<b>n_risk_flags</b> (AUC {NF['n_risk_flags']['auc_valid']}) gộp 7 tín hiệu nhị phân hiếm thành một thang đo. Tỉ lệ "
    "gian lận tăng gần như theo cấp số nhân: " + ", ".join(f"{int(a)} cờ → {100*b:.1f}%" for a, b, _ in nr[:6]) + ".",
    f"<b>risk_plus_velocity</b> (AUC {NF['risk_plus_velocity']['auc_valid']}) và <b>risk_x_velocity</b> kết hợp hai biến "
    "số mạnh nhất. Ranh giới tách lớp thật có dạng chéo (rủi ro cao <i>và</i> tốc độ cao); cây chỉ cắt song song với trục "
    "nên cần nhiều bậc thang để xấp xỉ đường chéo, trong khi tổng hai biến biến đường chéo đó thành một ngưỡng duy nhất.",
    f"<b>te_auth_x_cvv</b> (AUC {NF['te_auth_x_cvv']['auc_valid']}) và <b>te_cat_x_auth</b> "
    f"({NF['te_cat_x_auth']['auc_valid']}) mã hoá <i>tương tác</i> giữa hai biến. Với mã ordinal, cây phải chia lần lượt "
    "theo từng cột; target encoding của tổ hợp cho ngay tỉ lệ gian lận của từng ô (nhóm, nhóm).",
    f"<b>velocity_vs_auth_mean</b> và <b>risk_vs_cat_mean</b> (nhóm B) đo mức bất thường so với nhóm cùng loại, "
    f"đạt AUC {NF['velocity_vs_auth_mean']['auc_valid']} và {NF['risk_vs_cat_mean']['auc_valid']}.",
    f"Một số đặc trưng yếu khi đứng riêng (amount_to_balance {NF['amount_to_balance']['auc_valid']}, "
    f"amount_vs_cat_median {NF['amount_vs_cat_median']['auc_valid']}, weak_auth_risky_merchant "
    f"{NF['weak_auth_risky_merchant']['auc_valid']}) vẫn được giữ: chúng có thể hữu ích khi kết hợp với biến khác, và cây "
    "tự bỏ qua biến không giúp giảm impurity. Ta ghi lại trung thực để người đọc tự đánh giá."])
BOX("<b>Target encoding không rò rỉ: out-of-fold + làm trơn.</b> Với nhóm <i>g</i> có <i>n(g)</i> giao dịch, trong "
    "đó <i>s(g)</i> là gian lận, và tỉ lệ gian lận chung <i>p</i>, giá trị mã hoá là "
    "<b>TE(g) = (s(g) + m·p) / (n(g) + m)</b> với m = 50. Đây là trung bình có trọng số giữa tỉ lệ của "
    "nhóm và tỉ lệ chung (tương đương ước lượng Bayes với prior Beta): nhóm nhỏ bị kéo về <i>p</i>, nhóm lớn giữ tỉ lệ "
    "của nó. Nếu tính TE trên toàn bộ train rồi dùng luôn cho train, nhãn của chính dòng đó nằm trong giá trị mã hoá của "
    "nó và cây sẽ \"nhìn thấy đáp án\". Vì vậy với train ta chia 5 fold phân tầng: giá trị của mỗi dòng được tính từ 4 "
    "fold <i>còn lại</i>. Với valid và test thì dùng bảng TE học trên toàn bộ train. <b>Kiểm chứng:</b> AUC của các cột "
    "TE trên train (out-of-fold) và trên valid gần như bằng nhau (bảng trên); nếu có rò rỉ, AUC trên train sẽ cao vọt.",
    "#EEF3F8", "#1F4E79")
dr = S["dropped_features"]
P("<b>Đã thử và loại bỏ</b> (AUC ≈ 0,50 hoặc trùng thông tin với biến có sẵn):")
UL([f"<b>{k}</b>: {v}." for k, v in dr.items()])
P("Lưu ý về <b>log_amount</b>: mọi biến đổi đơn điệu của <i>một</i> biến đều vô ích với cây (mục 4.4), nên đặc trưng mới "
  "chỉ có giá trị khi nó <b>kết hợp nhiều cột</b> hoặc mang thông tin từ ngoài dòng (thống kê nhóm, tỉ lệ gian lận).")

H2("4.7 Kiểm tra rò rỉ dữ liệu (leakage)")
UL(["<b>Rò rỉ theo cột:</b> không biến nào có AUC đơn biến gần 1. Cột đáng ngờ nhất theo tên là "
    "<i>is_ai_generated_scam_attempt</i> (nghe như kết luận sau điều tra), nhưng khi cờ bật tỉ lệ gian lận chỉ 15,2%, "
    "tức không phải bản sao của nhãn, nên được giữ. Khi đưa vào thực tế cần xác nhận cờ này có sẵn <i>tại thời điểm</i> "
    "giao dịch.",
    "<b>Rò rỉ theo quy trình:</b> chia train/valid trước; mọi encoder, thống kê nhóm, bảng tần suất chỉ học trên train; "
    "target encoding trên train tính out-of-fold, và AUC train/valid của nó khớp nhau (mục 4.6).",
    "<b>Rò rỉ theo thời gian:</b> không có cột ngày giờ tuyệt đối (chỉ có giờ trong ngày, thứ trong tuần) và id không liên "
    "quan tới nhãn, nên chia ngẫu nhiên là hợp lệ."])

H2("4.8 Chia tập train / validation")
sp = S["split"]
rows = [["Tập", "Số dòng", "Tỉ lệ gian lận", "Vai trò"],
        ["train_clean", f"{sp['train'][0]:,}", pct(sp["train"][1]), "Huấn luyện, tinh chỉnh bằng cross-validation"],
        ["valid_clean", f"{sp['valid'][0]:,}", pct(sp["valid"][1]), "Đánh giá độc lập, chọn mô hình"],
        ["test_clean", f"{sp['test'][0]:,}", "không nhãn", "Dự đoán để nộp (giữ cột id)"]]
TABLE(rows, [3, 2.8, 3, 7.7], "Kết quả chia dữ liệu (80/20, stratify = is_fraud, random_state = 42)")
P("Phân tầng giữ tỉ lệ gian lận gần như tuyệt đối giữa hai tập. Với 2 338 mẫu dương trong valid, ước lượng AUC đủ ổn "
  "định. Khi tinh chỉnh siêu tham số nên dùng <b>StratifiedKFold</b> trên train_clean và chỉ chạm vào valid ở cuối.")

H2("4.9 Xử lý mất cân bằng lớp")
P("Ta <b>không lấy mẫu lại (SMOTE/undersampling) trong bước tiền xử lý</b>, vì: (i) mục tiêu là xác suất/xếp hạng "
  "(AUC), mà lấy mẫu lại làm lệch xác suất dự đoán; (ii) SMOTE nội suy điểm giả giữa các mẫu dương, với biến rời rạc "
  "(cờ, mã nhóm) sinh ra giá trị vô nghĩa như 0,4 cờ; (iii) nếu lấy mẫu lại trước khi chia sẽ gây rò rỉ. Thay vào đó, "
  "xử lý ở mô hình:")
UL([f"DecisionTree / RandomForest / Bagging: <i>class_weight='balanced'</i> (hoặc 'balanced_subsample' cho RF).",
    f"XGBoost / LightGBM: <i>scale_pos_weight ≈ {S['scale_pos_weight']}</i> (= số âm / số dương trên train_clean). "
    "HistGradientBoosting: <i>class_weight='balanced'</i>.",
    "Đánh giá bằng ROC-AUC (chính) và PR-AUC; nếu cần nhãn cứng thì chọn ngưỡng trên valid thay vì dùng 0,5.",
    "Nếu muốn thử lấy mẫu lại thì chỉ làm <b>bên trong</b> từng fold của train (imblearn Pipeline)."])

H2("4.10 Tối ưu kiểu dữ liệu")
P(f"Ép int64 → int8/int16 và float64 → float32 giảm bộ nhớ của train+valid từ {S['memory_mb_raw']} MB xuống "
  f"<b>{S['memory_mb_clean']} MB</b> (≈ {S['memory_mb_raw']/S['memory_mb_clean']:.1f} lần), giúp Random Forest nhiều "
  "cây chạy nhanh hơn. float32 không ảnh hưởng tới cây vì scikit-learn vốn chuyển dữ liệu sang float32 khi huấn luyện.")

# ====================================================================== 5. Trước/sau
H1("5. So sánh trước và sau tiền xử lý")
rows = [["Tiêu chí", "Trước (train.csv)", "Sau (train_clean + valid_clean)"],
        ["Số dòng", f"{n_tr:,}", f"{sp['train'][0]:,} + {sp['valid'][0]:,}"],
        ["Số cột đặc trưng", "25 (gồm id)", f"{len(S['features_final'])} (bỏ id, thêm {len(NF)})"],
        ["Kiểu dữ liệu", "int64, float64, str, bool", ", ".join(f"{k} × {v}" for k, v in S["dtypes_clean"].items())],
        ["Biến phân loại", "chuỗi ký tự", "số nguyên 0…k−1 (encoders.json)"],
        ["Biến boolean", "True/False", "0/1"],
        ["Giá trị thiếu", "0", "0"],
        ["Ngoại lai", "có (đuôi dài)", "giữ nguyên (có chủ đích)"],
        ["Thang đo", "gốc", "gốc (không scaling, có chủ đích)"],
        ["Bộ nhớ", f"{S['memory_mb_raw']} MB", f"{S['memory_mb_clean']} MB"],
        ["Tỉ lệ gian lận", pct(fr), f"{pct(sp['train'][1])} / {pct(sp['valid'][1])}"],
        ["Biến mạnh nhất (AUC đơn biến)", f"merchant_risk_score {auc['merchant_risk_score']}",
         (lambda k: f"{k} {NF[k]['auc_valid']}")(max(NF, key=lambda k: NF[k]['auc_valid']))]]
TABLE(rows, [4.6, 5.2, 6.7], "Tổng hợp trước / sau")
rows = [["Biến", "min", "Q1", "trung vị", "Q3", "max", "TB", "độ lệch"]]
for d in S["describe_raw"]:
    rows.append([d["feature"], f"{d['min']:g}", f"{d['25%']:g}", f"{d['50%']:g}", f"{d['75%']:g}",
                 f"{d['max']:g}", f"{d['mean']:.2f}", f"{d['skew']:.2f}"])
TABLE(rows, [4.6, 1.4, 1.6, 1.7, 1.6, 1.9, 1.8, 1.6],
      "Thống kê mô tả các biến số gốc (giữ nguyên sau tiền xử lý vì không biến đổi giá trị)")

# ====================================================================== 6. Kiểm tra
H1("6. Kiểm tra bằng mô hình cây: đặc trưng mới có giúp không?")
P("sanity_check.py huấn luyện 4 họ mô hình với siêu tham số hợp lý, chưa tinh chỉnh, trên train_clean và đánh giá trên "
  "valid_clean. Ta thêm dần từng nhóm đặc trưng (ablation) để thấy mỗi nhóm đóng góp bao nhiêu.")
FIGURE("09_sanity_check.png", "ROC-AUC và PR-AUC trên tập valid theo từng bộ đặc trưng.", 16.5)
short = {f: f.replace("Gốc (24 biến)", "Gốc").replace("+ 2 đặc trưng bản đầu", "+2 bản đầu")
         .replace("+ nhóm A (theo dòng)", "+A").replace("+ nhóm A, B, C", "+A,B,C").replace("+ tất cả (A, B, C, D)", "+tất cả")
         for f in SETS}
for key, nm in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]:
    rows = [["Mô hình"] + [f"{short[f]} ({R[(f, labels[0])]['n_features']})" for f in SETS]]
    for m in labels:
        vals = [R[(f, m)][key] for f in SETS]
        bst = max(vals)
        rows.append([m] + [f"<b>{v:.4f}</b>" if v == bst else f"{v:.4f}" for v in vals])
    TABLE(rows, [4.6] + [2.4] * len(SETS), f"{nm} trên valid (số trong ngoặc là số biến; in đậm = tốt nhất của dòng)"
          + ("; PR-AUC ngẫu nhiên = 0,0167" if key == "pr_auc" else ""))
FIGURE("11_rf_importance.png", "Độ quan trọng (giảm impurity trung bình) của Random Forest trên bộ đặc trưng đầy đủ.", 13)
P("Nhận xét:")
UL(COMMENTS)

# ====================================================================== 7. Sử dụng
H1("7. Các tệp đầu ra và cách dùng")
rows = [["Tệp", "Nội dung"],
        ["preprocessing.py", "Toàn bộ EDA + tiền xử lý; tạo figures/, data_clean/, reports/stats.json"],
        ["features.py", "Lớp FeatureBuilder: tạo 24 đặc trưng mới (fit trên train, transform cho valid/test)"],
        ["sanity_check.py", "Huấn luyện 4 họ mô hình cây với 5 bộ đặc trưng (ablation)"],
        ["make_report.py", "Sinh báo cáo PDF này"],
        ["data_clean/train_clean.(parquet|csv)", f"{sp['train'][0]:,} dòng, {len(S['features_final'])} đặc trưng + is_fraud"],
        ["data_clean/valid_clean.(parquet|csv)", f"{sp['valid'][0]:,} dòng, cùng cấu trúc"],
        ["data_clean/test_clean.(parquet|csv)", f"{sp['test'][0]:,} dòng, id + {len(S['features_final'])} đặc trưng"],
        ["data_clean/encoders.json", "Ánh xạ mã hoá phân loại, công thức đặc trưng mới, bảng target encoding"],
        ["figures/*.png", "Các biểu đồ EDA dùng trong báo cáo"]]
TABLE(rows, [6, 10.5])
P("Ví dụ dùng dữ liệu sạch:")
CODE("""import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

tr = pd.read_parquet("data_clean/train_clean.parquet")
va = pd.read_parquet("data_clean/valid_clean.parquet")
te = pd.read_parquet("data_clean/test_clean.parquet")
X, y = tr.drop(columns="is_fraud"), tr["is_fraud"]

rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=42)
rf.fit(X, y)
print(roc_auc_score(va["is_fraud"], rf.predict_proba(va[X.columns])[:, 1]))

# Nộp bài: huấn luyện lại trên train + valid rồi dự đoán test
sub = pd.DataFrame({"id": te["id"], "is_fraud": rf.predict_proba(te[X.columns])[:, 1]})
sub.to_csv("submission.csv", index=False)""")
P("<b>Bước tiếp theo đề xuất:</b> tinh chỉnh siêu tham số bằng StratifiedKFold (max_depth, min_samples_leaf cho cây; "
  "n_estimators, max_features cho RF; learning_rate, số cây, max_leaf_nodes cho Boosting), xem feature importance / "
  "permutation importance để thảo luận biến nào quan trọng, và so sánh đường cong bias–variance giữa các phương pháp.")

# ====================================================================== Phụ lục
H1("Phụ lục: bảng mã hoá biến phân loại")
for c, m in S["cat_maps"].items():
    P(f"<b>{c}</b>: " + "; ".join(f"{k} = {v}" for k, v in m.items()))

def on_page(canv, doc):
    if doc.page == 1:
        return
    canv.saveState(); canv.setFont("Arial", 8); canv.setFillColor(colors.grey)
    canv.drawString(2 * cm, 1.2 * cm, "CS115 · Báo cáo tiền xử lý dữ liệu cho mô hình cây")
    canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Trang {doc.page}")
    canv.restoreState()

doc = SimpleDocTemplate(str(REP / "Bao_cao_tien_xu_ly.pdf"), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                        topMargin=2 * cm, bottomMargin=2 * cm, title="Báo cáo tiền xử lý dữ liệu",
                        author="CS115")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("Đã tạo", REP / "Bao_cao_tien_xu_ly.pdf")
