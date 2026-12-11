"""
Phân tích kết quả: đồ thị so sánh + bảng Excel chi tiết + file nộp bài.
Tự chạy sau khi orchestrator.py xong. Có thể chạy tay:  python analyze.py
Đầu vào : results/all_results.jsonl, results/preds/*.npy, ../data_clean/valid_clean.parquet
Đầu ra  : results/figures/*.png, results/Ket_qua_mo_hinh.xlsx, results/TOM_TAT.md,
          results/submission_*.csv
"""
import json, sys, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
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
# [code_tong_hop] Kết quả vẫn ghi vào chỗ cũ: <gốc dự án>/modeling/results (không để lẫn vào thư mục code)
RES = ROOT / "modeling" / "results"; FIG = RES / "figures"; FIG.mkdir(parents=True, exist_ok=True)
PRED = RES / "preds"
DATA = ROOT / "data_clean"

import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130, "axes.grid": True, "grid.alpha": .25})

FAM_ORDER = ["LogisticRegression", "DecisionTree", "Bagging", "RandomForest", "ExtraTrees", "XGBoost-RF", "LightGBM-RF",
             "AdaBoost", "GradientBoosting", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost", "Voting", "Stacking"]
GROUP = {"LogisticRegression": "Baseline (tuyến tính)", "Voting": "Ensemble", "Stacking": "Ensemble", "DecisionTree": "Cây đơn", "Bagging": "Bagging", "RandomForest": "Bagging (rừng)",
         "ExtraTrees": "Bagging (rừng)", "XGBoost-RF": "Bagging (rừng)", "LightGBM-RF": "Bagging (rừng)",
         "AdaBoost": "Boosting", "GradientBoosting": "Boosting", "HistGradientBoosting": "Boosting",
         "XGBoost": "Boosting", "LightGBM": "Boosting", "CatBoost": "Boosting"}
COLORS = {"LogisticRegression": "#000000", "Voting": "#5d3a9b", "Stacking": "#00796b", "DecisionTree": "#7f7f7f", "Bagging": "#9467bd", "RandomForest": "#2ca02c", "ExtraTrees": "#98df8a",
          "XGBoost-RF": "#17becf", "LightGBM-RF": "#bcbd22", "AdaBoost": "#8c564b", "GradientBoosting": "#e377c2",
          "HistGradientBoosting": "#ff7f0e", "XGBoost": "#d62728", "LightGBM": "#1f77b4", "CatBoost": "#ffbb00"}
LR_BASELINE = None  # đọc từ ../reports/lr_baseline.json nếu có


def boxplot(ax, data, labels, **kw):
    try:
        return ax.boxplot(data, tick_labels=labels, **kw)
    except TypeError:
        return ax.boxplot(data, labels=labels, **kw)


_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.close()
    print("  ->", name)


def fmt_val(v):
    if v is None: return "None"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{x}" for k, x in v.items()) + "}"
    return str(v)


def fmt_params(p):
    return ", ".join(f"{k}={fmt_val(v)}" for k, v in p.items())


# ---------------------------------------------------------------- numpy metrics (không phụ thuộc sklearn)
def roc_curve_np(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    d = np.where(np.diff(p))[0]; idx = np.r_[d, len(y) - 1]
    tps = np.cumsum(y)[idx]; fps = (idx + 1) - tps
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]]


def pr_curve_np(y, p):
    o = np.argsort(-p, kind="mergesort"); y = y[o]; p = p[o]
    d = np.where(np.diff(p))[0]; idx = np.r_[d, len(y) - 1]
    tps = np.cumsum(y)[idx]; fps = (idx + 1) - tps
    prec = tps / (tps + fps); rec = tps / tps[-1]
    return np.r_[1, prec], np.r_[0, rec]


def auc_np(y, p):
    f, t = roc_curve_np(y, p); return float(_trapz(t, f))


def ap_np(y, p):
    pr, rc = pr_curve_np(y, p); return float(np.sum(np.diff(rc) * pr[1:]))


def best_f1_np(y, p):
    pr, rc = pr_curve_np(y, p); f = 2 * pr * rc / np.clip(pr + rc, 1e-12, None); return float(f.max())


# ---------------------------------------------------------------- nạp dữ liệu
def load_results():
    f = RES / "all_results.jsonl"
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["ok"] = df["status"].eq("ok")
    return df


def load_valid_y():
    for fn, rd in [("valid_clean.parquet", lambda f: pd.read_parquet(f, columns=["is_fraud"])),
                   ("valid_clean.csv", lambda f: pd.read_csv(f, usecols=["is_fraud"]))]:
        try:
            return rd(DATA / fn)["is_fraud"].astype(int).values
        except Exception:
            continue
    return None


def load_test_id():
    for fn, rd in [("test_clean.parquet", lambda f: pd.read_parquet(f, columns=["id"])),
                   ("test_clean.csv", lambda f: pd.read_csv(f, usecols=["id"]))]:
        try:
            return rd(DATA / fn)["id"].values
        except Exception:
            continue
    return None


def pred(jid, part="valid"):
    f = PRED / f"PRED_{jid}_{part}.npy"
    return np.load(f).astype(np.float64) if f.exists() else None


# ---------------------------------------------------------------- bảng Excel
METRIC_COLS = [
    ("valid_roc_auc", "ROC-AUC (valid)"), ("valid_roc_auc_lo", "ROC-AUC CI95 thấp"), ("valid_roc_auc_hi", "ROC-AUC CI95 cao"),
    ("valid_pr_auc", "PR-AUC (valid)"), ("valid_pr_auc_lo", "PR-AUC CI95 thấp"), ("valid_pr_auc_hi", "PR-AUC CI95 cao"),
    ("valid_log_loss", "Log-loss"), ("valid_brier", "Brier"),
    ("valid_best_f1", "F1 tốt nhất"), ("valid_best_threshold", "Ngưỡng F1 tốt nhất"),
    ("valid_precision_best", "Precision @ngưỡng tốt"), ("valid_recall_best", "Recall @ngưỡng tốt"),
    ("valid_mcc_best", "MCC @ngưỡng tốt"), ("valid_bal_acc_best", "Balanced acc @ngưỡng tốt"),
    ("valid_f1_05", "F1 @0.5"), ("valid_precision_05", "Precision @0.5"), ("valid_recall_05", "Recall @0.5"),
    ("valid_accuracy_05", "Accuracy @0.5"), ("valid_tpr_at_fpr1", "Recall @FPR=1%"),
    ("valid_tp_best", "TP"), ("valid_fp_best", "FP"), ("valid_fn_best", "FN"), ("valid_tn_best", "TN"),
    ("train_roc_auc", "ROC-AUC (train)"), ("gap_auc", "Chênh lệch train−valid AUC"), ("train_pr_auc", "PR-AUC (train)"),
]
INFO_COLS = [("rank_pr", "Hạng PR-AUC"), ("id", "Mã"), ("family", "Họ mô hình"), ("group", "Nhóm"),
             ("variant", "Loại"), ("sweep_param", "Tham số quét"), ("sweep_value_s", "Giá trị quét"),
             ("feature_set", "Bộ đặc trưng"), ("n_features", "Số biến"), ("params_s", "Siêu tham số")]
TAIL_COLS = [("n_trees_used", "Số cây/vòng dùng"), ("early_stop", "Early stop (vòng)"),
             ("fit_seconds", "Thời gian huấn luyện (s)"), ("predict_seconds_valid", "Thời gian dự đoán valid (s)"),
             ("shard", "Kernel")]


def prepare_table(df):
    d = df[df.ok].copy()
    d["group"] = d.family.map(GROUP)
    d["gap_auc"] = d.train_roc_auc - d.valid_roc_auc
    d["params_s"] = d.params.apply(fmt_params)
    d["sweep_value_s"] = d.sweep_value.apply(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt_val(v))
    bi = d.get("best_iteration"); hs = d.get("size_n_trees")
    d["n_trees_used"] = (bi if bi is not None else pd.Series(np.nan, index=d.index))
    if hs is not None:
        d["n_trees_used"] = d["n_trees_used"].fillna(hs)
    for c, _ in METRIC_COLS + TAIL_COLS + INFO_COLS:
        if c not in d:
            d[c] = np.nan
    d["rank_pr"] = d.valid_pr_auc.rank(ascending=False, method="min").astype(int)
    d["rank_roc"] = d.valid_roc_auc.rank(ascending=False, method="min").astype(int)
    d["fam_order"] = d.family.map({f: i for i, f in enumerate(FAM_ORDER)})
    return d.sort_values("valid_pr_auc", ascending=False)


def write_excel(d, df_all, extra_rows):
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.utils import get_column_letter
    path = RES / "Ket_qua_mo_hinh.xlsx"
    cols = INFO_COLS + METRIC_COLS + TAIL_COLS
    main = d[[c for c, _ in cols]].rename(columns=dict(cols))
    # bảng CSV gọn (UTF-8 có BOM để Excel mở đúng tiếng Việt)
    csv_cols = [("id", "model_id"), ("family", "family"), ("group", "group"), ("variant", "variant"),
                ("sweep_param", "sweep_param"), ("sweep_value_s", "sweep_value"), ("feature_set", "feature_set"),
                ("params_s", "hyperparameters"), ("valid_roc_auc", "roc_auc"), ("valid_pr_auc", "pr_auc"),
                ("valid_best_f1", "f1_best_threshold"), ("valid_precision_best", "precision_best_threshold"),
                ("valid_recall_best", "recall_best_threshold"), ("valid_best_threshold", "best_threshold"),
                ("valid_f1_05", "f1_at_0.5"), ("valid_precision_05", "precision_at_0.5"), ("valid_recall_05", "recall_at_0.5"),
                ("valid_accuracy_05", "accuracy_at_0.5"), ("valid_bal_acc_best", "balanced_acc_best_threshold"),
                ("valid_mcc_best", "mcc_best_threshold"), ("valid_tpr_at_fpr1", "recall_at_fpr_1pct"),
                ("valid_log_loss", "log_loss"), ("valid_brier", "brier"), ("train_roc_auc", "train_roc_auc"),
                ("gap_auc", "overfit_gap_auc"), ("n_trees_used", "n_trees_used"), ("fit_seconds", "train_seconds"),
                ("predict_seconds_valid", "predict_seconds_valid")]
    d[[c for c, _ in csv_cols]].rename(columns=dict(csv_cols)).to_csv(RES / "ket_qua_tat_ca_model.csv", index=False, encoding="utf-8-sig")
    d.sort_values("valid_pr_auc", ascending=False).groupby("family", sort=False).head(1)[[c for c, _ in csv_cols]] \
        .rename(columns=dict(csv_cols)).to_csv(RES / "ket_qua_tot_nhat_moi_ho.csv", index=False, encoding="utf-8-sig")

    best = d.sort_values("valid_pr_auc", ascending=False).groupby("family", sort=False).head(1)
    best = best.sort_values("fam_order")
    bcols = [("family", "Họ mô hình"), ("group", "Nhóm"), ("id", "Mã"), ("valid_roc_auc", "ROC-AUC"),
             ("valid_roc_auc_lo", "CI thấp"), ("valid_roc_auc_hi", "CI cao"), ("valid_pr_auc", "PR-AUC"),
             ("valid_pr_auc_lo", "CI thấp "), ("valid_pr_auc_hi", "CI cao "), ("valid_best_f1", "F1 tốt nhất"),
             ("valid_precision_best", "Precision"), ("valid_recall_best", "Recall"), ("valid_mcc_best", "MCC"),
             ("valid_tpr_at_fpr1", "Recall @FPR1%"), ("valid_log_loss", "Log-loss"), ("train_roc_auc", "AUC train"),
             ("gap_auc", "Chênh lệch"), ("n_trees_used", "Số cây"), ("fit_seconds", "Thời gian (s)"),
             ("params_s", "Siêu tham số")]
    bt = best[[c for c, _ in bcols]].rename(columns=dict(bcols))

    summ = d.groupby("family").agg(**{
        "Số cấu hình": ("id", "count"),
        "ROC-AUC tốt nhất": ("valid_roc_auc", "max"), "ROC-AUC trung vị": ("valid_roc_auc", "median"),
        "ROC-AUC tệ nhất": ("valid_roc_auc", "min"), "PR-AUC tốt nhất": ("valid_pr_auc", "max"),
        "PR-AUC trung vị": ("valid_pr_auc", "median"), "PR-AUC tệ nhất": ("valid_pr_auc", "min"),
        "F1 tốt nhất": ("valid_best_f1", "max"), "Chênh lệch AUC trung vị": ("gap_auc", "median"),
        "Thời gian trung vị (s)": ("fit_seconds", "median"), "Tổng thời gian (phút)": ("fit_seconds", lambda s: s.sum() / 60)})
    summ = summ.reindex([f for f in FAM_ORDER if f in summ.index]).reset_index().rename(columns={"family": "Họ mô hình"})

    with pd.ExcelWriter(path, engine="openpyxl") as W:
        intro = pd.DataFrame({"Nội dung": [
            "Bài toán: phát hiện giao dịch gian lận (is_fraud), dữ liệu đã tiền xử lý (48 biến), train 559 968 dòng / valid 139 992 dòng (tỉ lệ gian lận 1,67%).",
            "Mọi mô hình huấn luyện trên train, đánh giá trên valid (không dùng valid để chọn số vòng; early stopping dùng 10% của train).",
            "Chỉ số chính: PR-AUC (Average Precision) — phù hợp dữ liệu mất cân bằng; ROC-AUC dùng làm chỉ số phụ. CI95 = khoảng tin cậy bootstrap 100 lần.",
            "F1/Precision/Recall/MCC 'tốt nhất' tính tại ngưỡng tối ưu F1 trên valid (lạc quan); cột '@0.5' dùng ngưỡng 0,5 mặc định.",
            "Chênh lệch train−valid AUC lớn = quá khớp (variance cao); AUC train ≈ valid nhưng thấp = thiếu khớp (bias cao).",
            "Sheet 'Tất cả mô hình': mọi cấu hình. 'Tốt nhất mỗi họ': cấu hình tốt nhất của từng họ. 'Tổng hợp theo họ': thống kê. Các sheet tên họ: siêu tham số tách cột.",
            "Sheet 'Quét tham số': thay 1 siêu tham số, giữ nguyên phần còn lại (one-factor-at-a-time) — dùng để vẽ đồ thị ảnh hưởng của siêu tham số.",
        ]})
        intro.to_excel(W, sheet_name="Giới thiệu", index=False)
        bt.to_excel(W, sheet_name="Tốt nhất mỗi họ", index=False)
        summ.to_excel(W, sheet_name="Tổng hợp theo họ", index=False)
        main.to_excel(W, sheet_name="Tất cả mô hình", index=False)
        if extra_rows is not None and len(extra_rows):
            extra_rows.to_excel(W, sheet_name="Ensemble", index=False)
        # quét tham số dạng dài
        rows = []
        for _, r in d.iterrows():
            for tag, x in (r.get("xs") if isinstance(r.get("xs"), dict) else {}).items():
                fam, prm = tag.split(":", 1)
                if prm in ("base", "random"):
                    continue
                rows.append({"Họ mô hình": fam, "Tham số": prm, "Giá trị": fmt_val(x), "Mã": r["id"],
                             "ROC-AUC": r.valid_roc_auc, "PR-AUC": r.valid_pr_auc, "F1 tốt nhất": r.valid_best_f1,
                             "ROC-AUC train": r.train_roc_auc, "Chênh lệch": r.gap_auc, "Số cây": r.n_trees_used,
                             "Thời gian (s)": r.fit_seconds})
        if rows:
            pd.DataFrame(rows).to_excel(W, sheet_name="Quét tham số", index=False)
        for fam in FAM_ORDER:
            s = d[d.family == fam]
            if s.empty:
                continue
            P = pd.json_normalize(s.params.tolist()).set_index(s.index)
            P.columns = [f"hp: {c}" for c in P.columns]
            t = pd.concat([s[["id", "variant", "sweep_param", "sweep_value_s", "feature_set"]], P,
                           s[["valid_roc_auc", "valid_pr_auc", "valid_best_f1", "valid_precision_best",
                              "valid_recall_best", "valid_log_loss", "train_roc_auc", "gap_auc",
                              "n_trees_used", "fit_seconds"]]], axis=1)
            t = t.rename(columns={"id": "Mã", "variant": "Loại", "sweep_param": "Tham số quét",
                                  "sweep_value_s": "Giá trị quét", "feature_set": "Bộ đặc trưng",
                                  "valid_roc_auc": "ROC-AUC", "valid_pr_auc": "PR-AUC", "valid_best_f1": "F1 tốt nhất",
                                  "valid_precision_best": "Precision", "valid_recall_best": "Recall",
                                  "valid_log_loss": "Log-loss", "train_roc_auc": "AUC train", "gap_auc": "Chênh lệch",
                                  "n_trees_used": "Số cây", "fit_seconds": "Thời gian (s)"})
            conv = lambda v: fmt_val(v) if isinstance(v, (dict, list)) else v
            t = t.map(conv) if hasattr(t, "map") else t.applymap(conv)
            t.to_excel(W, sheet_name=fam[:31], index=False)
        bad = df_all[~df_all.ok]
        if len(bad):
            bad[["id", "family", "status", "error"]].assign(params=bad.params.apply(fmt_params)).to_excel(
                W, sheet_name="Lỗi - chưa chạy", index=False)

        hdr = PatternFill("solid", fgColor="1F4E79")
        for ws in W.book.worksheets:
            ws.freeze_panes = "B2" if ws.title != "Giới thiệu" else None
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF"); c.fill = hdr
                c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[1].height = 32
            for i, col in enumerate(ws.columns, 1):
                head = str(col[0].value or "")
                width = 14
                if head in ("Siêu tham số",): width = 90
                elif head in ("Nội dung",): width = 150
                elif head.startswith("hp:"): width = max(10, min(22, len(head)))
                elif head in ("Họ mô hình", "Tham số quét", "Tham số", "Nhóm"): width = 20
                ws.column_dimensions[get_column_letter(i)].width = width
                if any(k in head for k in ("AUC", "F1", "Precision", "Recall", "MCC", "Log-loss", "Brier",
                                           "Accuracy", "acc", "Chênh lệch", "Ngưỡng", "CI")):
                    for c in col[1:]:
                        c.number_format = "0.0000"
                    if head in ("ROC-AUC (valid)", "PR-AUC (valid)", "ROC-AUC", "PR-AUC", "F1 tốt nhất",
                                "PR-AUC tốt nhất", "ROC-AUC tốt nhất"):
                        L = get_column_letter(i)
                        ws.conditional_formatting.add(f"{L}2:{L}{ws.max_row}", ColorScaleRule(
                            start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50,
                            mid_color="FFEB84", end_type="max", end_color="63BE7B"))
                if "Thời gian" in head:
                    for c in col[1:]:
                        c.number_format = "0.0"
            ws.auto_filter.ref = ws.dimensions
    print("  ->", path.name)


# ---------------------------------------------------------------- đồ thị
def fig_best_per_family(d):
    best = d.sort_values("valid_pr_auc", ascending=False).groupby("family").head(1)
    best = best.sort_values("valid_pr_auc")
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(best) + 1.8), sharey=True)
    for ax, m, lab in [(axes[0], "valid_roc_auc", "ROC-AUC"), (axes[1], "valid_pr_auc", "PR-AUC")]:
        v = best[m].values
        lo, hi = best.get(m + "_lo"), best.get(m + "_hi")
        err = None if lo is None else np.vstack([v - lo.values, hi.values - v])
        ax.barh(best.family, v, color=[COLORS[f] for f in best.family], xerr=err, capsize=3, alpha=.9)
        right = v if hi is None else np.maximum(v, hi.values)
        for y, (x, rx) in enumerate(zip(v, right)):
            ax.text(rx, y, f"  {x:.4f}", va="center", fontsize=8)
        lo_lim = np.nanmin(v) - (0.03 if m == "valid_roc_auc" else 0.08)
        ax.set_xlim(max(0, lo_lim), min(1, np.nanmax(v) + (0.02 if m == "valid_roc_auc" else 0.07)))
        if LR_BASELINE and m in ("valid_roc_auc", "valid_pr_auc"):
            ax.axvline(LR_BASELINE[m], color="k", ls="--", lw=1, label="Logistic Regression (baseline)")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_title(f"{lab} trên valid — cấu hình tốt nhất của mỗi họ", fontsize=10)
    save("01_best_per_family.png")


def fig_distribution(d):
    fams = [f for f in FAM_ORDER if f in set(d.family)]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    for ax, m, lab in [(axes[0], "valid_roc_auc", "ROC-AUC"), (axes[1], "valid_pr_auc", "PR-AUC")]:
        data = [d.loc[d.family == f, m].values for f in fams]
        boxplot(ax, data, fams, showfliers=False, widths=.55)
        rng = np.random.default_rng(0)
        for i, (f, v) in enumerate(zip(fams, data), 1):
            ax.scatter(i + rng.uniform(-.2, .2, len(v)), v, s=12, color=COLORS[f], alpha=.75, edgecolor="none")
        ax.set_ylabel(lab); ax.tick_params(axis="x", rotation=20, labelsize=8.5)
        q = np.nanpercentile(d[m], 3)
        ax.set_ylim(q - 0.01, d[m].max() + 0.005)
        ax.set_title(f"Phân bố {lab} của tất cả cấu hình theo họ (mỗi chấm = 1 mô hình; trục y cắt ở phân vị 3%)",
                     fontsize=10)
    save("02_distribution_all_configs.png")


def fig_time_tradeoff(d):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for f in FAM_ORDER:
        s = d[d.family == f]
        if len(s):
            ax.scatter(s.fit_seconds.clip(lower=0.1), s.valid_pr_auc, s=22, alpha=.75, color=COLORS[f], label=f)
    # đường Pareto
    s = d.sort_values("fit_seconds"); best = -1; px, py = [], []
    for t, v in zip(s.fit_seconds, s.valid_pr_auc):
        if v > best:
            best = v; px.append(t); py.append(v)
    ax.step(px, py, where="post", color="k", lw=1, alpha=.6, label="Biên Pareto")
    ax.set_xscale("log"); ax.set_xlabel("Thời gian huấn luyện (giây, thang log; cây/boosting: 1 luồng CPU, LR/Voting/Stacking: 4 luồng)")
    ax.set_ylabel("PR-AUC (valid)"); ax.set_ylim(np.nanpercentile(d.valid_pr_auc, 3) - .01, d.valid_pr_auc.max() + .01)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right"); ax.set_title("Đánh đổi độ chính xác — thời gian huấn luyện")
    save("03_accuracy_vs_time.png")


def fig_overfit(d):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    for f in FAM_ORDER:
        s = d[d.family == f]
        if len(s):
            ax.scatter(s.train_roc_auc, s.valid_roc_auc, s=20, alpha=.75, color=COLORS[f], label=f)
    lo = min(np.nanpercentile(d.valid_roc_auc, 2), np.nanpercentile(d.train_roc_auc, 2)) - .005
    ax.plot([lo, 1], [lo, 1], "k--", lw=.8, label="train = valid")
    ax.set_xlim(lo, 1.002); ax.set_ylim(lo, d.valid_roc_auc.max() + .004)
    ax.set_xlabel("ROC-AUC trên train (mẫu 100k)"); ax.set_ylabel("ROC-AUC trên valid")
    ax.set_title("Quá khớp: điểm càng xa phải đường chéo → càng quá khớp (variance cao)")
    ax.legend(fontsize=7.5, ncol=2)
    save("04_overfitting_train_vs_valid.png")


def _sort_key(v):
    if v is None: return (0, 0, "")
    if isinstance(v, bool): return (1, int(v), "")
    if isinstance(v, (int, float)): return (2, v, "")
    return (3, 0, str(v))


def fig_sweeps(d):
    for fam in FAM_ORDER:
        s = d[d.family == fam]
        sweeps = {}
        for _, r in s.iterrows():
            for tag, x in (r.get("xs") if isinstance(r.get("xs"), dict) else {}).items():
                prm = tag.split(":", 1)[1]
                if prm in ("base", "random"):
                    continue
                sweeps.setdefault(prm, []).append((x, r))
        sweeps = {k: v for k, v in sweeps.items() if len(v) >= 2}
        if not sweeps:
            continue
        n = len(sweeps); nc = min(4, n); nr = math.ceil(n / nc)
        fig, axes = plt.subplots(nr, nc, figsize=(4.1 * nc, 3.3 * nr), squeeze=False)
        for ax, (prm, pts) in zip(axes.ravel(), sweeps.items()):
            pts = sorted(pts, key=lambda t: _sort_key(t[0]))
            xs = [fmt_val(x) for x, _ in pts]; pos = np.arange(len(pts))
            va = [r.valid_roc_auc for _, r in pts]; vp = [r.valid_pr_auc for _, r in pts]
            tr = [r.train_roc_auc for _, r in pts]
            ax.plot(pos, va, "o-", color="#1f77b4", label="ROC-AUC valid", ms=4)
            ax.plot(pos, tr, "s--", color="#1f77b4", alpha=.45, label="ROC-AUC train", ms=3)
            ax2 = ax.twinx(); ax2.grid(False)
            ax2.plot(pos, vp, "^-", color="#d62728", label="PR-AUC valid", ms=4)
            ax2.tick_params(axis="y", colors="#d62728", labelsize=7.5)
            ax.tick_params(axis="y", colors="#1f77b4", labelsize=7.5)
            ax.set_xticks(pos, xs, rotation=35 if max(len(x) for x in xs) > 4 else 0, fontsize=7.5, ha="right" if max(len(x) for x in xs) > 4 else "center")
            ax.set_title(prm, fontsize=9.5)
            i = int(np.nanargmax(vp)); ax2.scatter([pos[i]], [vp[i]], s=90, facecolor="none", edgecolor="k", zorder=5)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        h = [Line2D([], [], color="#1f77b4", marker="o", label="ROC-AUC valid (trục trái)"),
             Line2D([], [], color="#1f77b4", marker="s", ls="--", alpha=.45, label="ROC-AUC train (trục trái)"),
             Line2D([], [], color="#d62728", marker="^", label="PR-AUC valid (trục phải)"),
             Line2D([], [], marker="o", ms=9, mfc="none", mec="k", ls="", label="tốt nhất (PR-AUC)")]
        fig.legend(handles=h, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(.5, 1.02))
        fig.suptitle(f"{fam}: ảnh hưởng của từng siêu tham số (các tham số khác giữ ở cấu hình gốc)", y=1.06, fontsize=11)
        save(f"05_sweep_{fam}.png")


def fig_curves(d):
    """AUC theo số cây cho cấu hình gốc của mỗi họ ensemble."""
    rows = []
    for fam in FAM_ORDER:
        s = d[(d.family == fam) & d.tag.astype(str).str.endswith(":base")]
        if len(s) and isinstance(s.iloc[0].get("curve"), list):
            c = [x for x in s.iloc[0]["curve"] if x and x[0] != "error"]
            if len(c) >= 3:
                rows.append((fam, np.array(c, float)))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for fam, c in rows:
        axes[0].plot(c[:, 0], c[:, 1], "-", color=COLORS[fam], label=fam, lw=1.6)
        axes[1].plot(c[:, 0], c[:, 2] - c[:, 1], "-", color=COLORS[fam], label=fam, lw=1.6)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Số cây (thang log)")
    axes[0].set_ylabel("ROC-AUC valid"); axes[0].set_title("Hiệu năng theo số cây (cấu hình gốc)")
    lo = np.nanpercentile(np.concatenate([c[:, 1] for _, c in rows]), 10)
    axes[0].set_ylim(lo - .01, max(c[:, 1].max() for _, c in rows) + .003)
    axes[1].set_ylabel("AUC train − AUC valid"); axes[1].set_title("Khoảng cách quá khớp theo số cây")
    axes[1].axhline(0, color="k", lw=.7)
    axes[0].legend(fontsize=8)
    save("06_auc_vs_n_trees.png")

    # RF / Bagging / ExtraTrees: đường cong theo các giá trị n_estimators lớn nhất
    for fam, key in [("RandomForest", "max_features"), ("Bagging", "base_max_depth"), ("GradientBoosting", "learning_rate"),
                     ("XGBoost", "learning_rate"), ("LightGBM", "learning_rate"), ("AdaBoost", "learning_rate"),
                     ("CatBoost", "learning_rate"), ("HistGradientBoosting", "learning_rate")]:
        s = d[d.family == fam]
        pts = []
        for _, r in s.iterrows():
            xs = r.get("xs") or {}
            if f"{fam}:{key}" in xs and isinstance(r.get("curve"), list):
                c = [x for x in r["curve"] if x and x[0] != "error"]
                if len(c) >= 3:
                    pts.append((xs[f"{fam}:{key}"], np.array(c, float)))
        if len(pts) < 2:
            continue
        pts.sort(key=lambda t: _sort_key(t[0]))
        cmap = plt.cm.viridis(np.linspace(0, .9, len(pts)))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for (x, c), col in zip(pts, cmap):
            axes[0].plot(c[:, 0], c[:, 1], color=col, label=f"{key}={fmt_val(x)}")
            axes[1].plot(c[:, 0], c[:, 2], color=col)
        for ax, t in zip(axes, ["ROC-AUC valid", "ROC-AUC train"]):
            ax.set_xscale("log"); ax.set_xlabel("Số cây / vòng lặp"); ax.set_title(t)
        allv = np.concatenate([c[:, 1] for _, c in pts])
        axes[0].set_ylim(np.nanpercentile(allv, 10) - .01, allv.max() + .003)
        axes[0].legend(fontsize=7.5)
        fig.suptitle(f"{fam}: đường học theo số cây với các giá trị {key} khác nhau", fontsize=10.5)
        save(f"07_curve_{fam}_{key}.png")


def fig_roc_pr(d, yv):
    best = d.sort_values("valid_pr_auc", ascending=False).groupby("family").head(1)
    best = best.sort_values("fam_order")
    have = [(r.family, r.id, pred(r.id)) for _, r in best.iterrows()]
    have = [h for h in have if h[2] is not None and len(h[2]) == len(yv)]
    if not have:
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for fam, jid, p in have:
        f, t = roc_curve_np(yv, p); pr, rc = pr_curve_np(yv, p)
        axes[0].plot(f, t, color=COLORS[fam], lw=1.3, label=f"{fam} ({auc_np(yv, p):.4f})")
        axes[1].plot(f, t, color=COLORS[fam], lw=1.3)
        axes[2].plot(rc, pr, color=COLORS[fam], lw=1.3, label=f"{fam} ({ap_np(yv, p):.4f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=.8); axes[0].set_title("Đường ROC — mô hình tốt nhất mỗi họ")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR (Recall)"); axes[0].legend(fontsize=7)
    axes[1].set_xlim(0, .05); axes[1].set_title("Phóng to vùng FPR ≤ 5%"); axes[1].set_xlabel("FPR")
    axes[2].axhline(yv.mean(), color="k", ls=":", lw=.8)
    axes[2].set_title("Đường Precision–Recall"); axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision")
    axes[2].legend(fontsize=7)
    save("08_roc_pr_curves.png")


def fig_importance(d):
    best = d.sort_values("valid_pr_auc", ascending=False).groupby("family").head(1)
    best = best[best.importance.apply(lambda x: isinstance(x, dict) and len(x) > 0)].sort_values("fam_order")
    if best.empty:
        return
    M = pd.DataFrame({r.family: pd.Series(r.importance) for _, r in best.iterrows()}).fillna(0)
    M = M.div(M.sum(), axis=1)
    top = M.mean(axis=1).sort_values(ascending=False).index[:25]
    M = M.loc[top]
    fig, ax = plt.subplots(figsize=(1.0 * M.shape[1] + 4, 9))
    im = ax.imshow(M.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=35, ha="right"); ax.set_yticks(range(len(top)), top, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{100*M.values[i,j]:.1f}", ha="center", va="center", fontsize=6.5)
    ax.grid(False); plt.colorbar(im, fraction=.03, label="Tỉ trọng độ quan trọng")
    ax.set_title("Độ quan trọng của biến (%, chuẩn hoá) — mô hình tốt nhất mỗi họ\n(sklearn: giảm impurity; XGB/LGB: gain; CatBoost: PredictionValuesChange)", fontsize=9.5)
    save("09_feature_importance.png")


def fig_confusion(d):
    best = d.sort_values("valid_pr_auc", ascending=False).groupby("family").head(1).sort_values("fam_order")
    n = len(best); nc = min(6, n); nr = math.ceil(n / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(2.7 * nc, 2.8 * nr), squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), best.iterrows()):
        m = np.array([[r.valid_tn_best, r.valid_fp_best], [r.valid_fn_best, r.valid_tp_best]], float)
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(m[i,j]):,}", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] / m[i].sum() > .5 else "black")
        ax.set_xticks([0, 1], ["Dự đoán 0", "Dự đoán 1"], fontsize=7); ax.set_yticks([0, 1], ["Thật 0", "Thật 1"], fontsize=7)
        ax.set_title(f"{r.family}\nngưỡng={r.valid_best_threshold:.3f}, F1={r.valid_best_f1:.3f}", fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Ma trận nhầm lẫn trên valid tại ngưỡng tối ưu F1 — mô hình tốt nhất mỗi họ", fontsize=10)
    save("10_confusion_matrices.png")


def fig_group_compare(d):
    """So sánh Cây đơn vs Bagging vs Boosting: top-5 mỗi nhóm."""
    g = d.groupby("group")
    order = ["Cây đơn", "Bagging", "Bagging (rừng)", "Boosting"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, m, lab in [(axes[0], "valid_roc_auc", "ROC-AUC valid"), (axes[1], "valid_pr_auc", "PR-AUC valid"),
                       (axes[2], "gap_auc", "AUC train − valid")]:
        data = [d.loc[d.group == o, m].dropna().values for o in order if o in g.groups]
        labs = [o for o in order if o in g.groups]
        boxplot(ax, data, labs, showfliers=False)
        for i, v in enumerate(data, 1):
            ax.scatter(np.full(len(v), i) + np.random.default_rng(1).uniform(-.15, .15, len(v)), v, s=8, alpha=.5)
        ax.set_title(lab); ax.tick_params(axis="x", labelsize=8)
        if m != "gap_auc":
            ax.set_ylim(np.nanpercentile(d[m], 3) - .01, d[m].max() + .005)
    fig.suptitle("So sánh theo nhóm phương pháp: cây đơn — bagging — boosting", fontsize=10.5)
    save("11_group_compare.png")


def ensemble_section(d, yv, te_id):
    """Trung bình xác suất của mô hình tốt nhất mỗi họ + tương quan dự đoán."""
    best = d[~d.family.isin(["Voting", "Stacking", "LogisticRegression"])]
    best = best.sort_values("valid_pr_auc", ascending=False).groupby("family").head(1).sort_values("valid_pr_auc", ascending=False)
    P, names = [], []
    for _, r in best.iterrows():
        p = pred(r.id)
        if p is not None and len(p) == len(yv):
            P.append(p); names.append(f"{r.family}")
    rows = []
    if len(P) >= 2:
        R = np.corrcoef(np.vstack([pd.Series(p).rank().values for p in P]))
        fig, ax = plt.subplots(figsize=(0.6 * len(P) + 3, 0.6 * len(P) + 2.5))
        im = ax.imshow(R, cmap="viridis", vmin=min(.5, R.min()), vmax=1); ax.grid(False)
        ax.set_xticks(range(len(P)), names, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(len(P)), names, fontsize=8)
        for i in range(len(P)):
            for j in range(len(P)):
                ax.text(j, i, f"{R[i,j]:.2f}", ha="center", va="center", fontsize=7, color="w" if R[i, j] < .85 else "k")
        plt.colorbar(im, fraction=.04); ax.set_title("Tương quan hạng (Spearman) giữa dự đoán của các họ trên valid", fontsize=9.5)
        save("12_prediction_correlation.png")
        rk = lambda p: pd.Series(p).rank(pct=True).values
        for k in (2, 3, 5, len(P)):
            if k > len(P):
                continue
            avg = np.mean(P[:k], axis=0); ravg = np.mean([rk(p) for p in P[:k]], axis=0)
            rows.append({"Ensemble": f"Trung bình xác suất top-{k} họ", "Thành phần": ", ".join(names[:k]),
                         "ROC-AUC": auc_np(yv, avg), "PR-AUC": ap_np(yv, avg), "F1 tốt nhất": best_f1_np(yv, avg)})
            rows.append({"Ensemble": f"Trung bình hạng top-{k} họ", "Thành phần": ", ".join(names[:k]),
                         "ROC-AUC": auc_np(yv, ravg), "PR-AUC": ap_np(yv, ravg), "F1 tốt nhất": best_f1_np(yv, ravg)})
        # Lưu ý: chọn top-k và đánh giá cùng trên valid -> hơi lạc quan
    # file nộp bài
    if te_id is not None:
        top = best.iloc[0]
        pt = pred(top.id, "test")
        if pt is not None and len(pt) == len(te_id):
            pd.DataFrame({"id": te_id, "is_fraud": pt}).to_csv(RES / f"submission_best_{top.id}.csv", index=False)
            print(f"  -> submission_best_{top.id}.csv")
        T = [pred(r.id, "test") for _, r in best.head(3).iterrows()]
        if all(t is not None and len(t) == len(te_id) for t in T) and len(T) == 3:
            pd.DataFrame({"id": te_id, "is_fraud": np.mean(T, axis=0)}).to_csv(RES / "submission_ensemble_top3.csv", index=False)
            print("  -> submission_ensemble_top3.csv")
    return pd.DataFrame(rows)


def write_summary(d, df_all, ens):
    best = d.sort_values("valid_pr_auc", ascending=False).groupby("family").head(1).sort_values("valid_pr_auc", ascending=False)
    L = ["# Tóm tắt kết quả thực nghiệm\n",
         f"Tổng số cấu hình: {len(df_all)} — chạy thành công {int(df_all.ok.sum())}, lỗi/chưa chạy {int((~df_all.ok).sum())}.\n",
         "Chỉ số đánh giá trên tập valid (139 992 giao dịch, 1,67% gian lận). Sắp xếp theo PR-AUC.\n",
         "| Hạng | Họ mô hình | Mã | ROC-AUC | PR-AUC | F1 tốt nhất | AUC train | Thời gian (s) |",
         "|---|---|---|---|---|---|---|---|"]
    for i, (_, r) in enumerate(best.iterrows(), 1):
        L.append(f"| {i} | {r.family} | {r.id} | {r.valid_roc_auc:.4f} | {r.valid_pr_auc:.4f} | {r.valid_best_f1:.4f} | "
                 f"{r.train_roc_auc:.4f} | {r.fit_seconds:.0f} |")
    top = best.iloc[0]
    L += ["", f"**Mô hình tốt nhất:** {top.family} ({top.id}) — PR-AUC {top.valid_pr_auc:.4f}, ROC-AUC {top.valid_roc_auc:.4f}.",
          f"Siêu tham số: `{fmt_params(top.params)}`", ""]
    if LR_BASELINE:
        L.append(f"Baseline Logistic Regression: ROC-AUC {LR_BASELINE['valid_roc_auc']:.4f}, PR-AUC {LR_BASELINE['valid_pr_auc']:.4f}.\n")
    if ens is not None and len(ens):
        try:
            tbl = ens.round(4).to_markdown(index=False)
        except Exception:
            tbl = "```\n" + ens.round(4).to_string(index=False) + "\n```"
        L += ["## Ensemble đơn giản (trung bình các họ tốt nhất)", "", tbl, "",
              "_Lưu ý: chọn thành phần và đánh giá cùng trên valid nên kết quả ensemble hơi lạc quan._", ""]
    L += ["## Danh sách đồ thị", ""] + [f"- figures/{p.name}" for p in sorted(FIG.glob("*.png"))]
    (RES / "TOM_TAT.md").write_text("\n".join(L), encoding="utf-8")
    print("  -> TOM_TAT.md")


def main():
    global LR_BASELINE
    try:
        lr = json.loads((ROOT / "reports" / "lr_baseline.json").read_text(encoding="utf-8"))
        r = [x for x in lr["results"] if "48" in x["data"] and x["class_weight"] == "none"][0]
        LR_BASELINE = {"valid_roc_auc": r["roc_auc"], "valid_pr_auc": r["pr_auc"]}
    except Exception:
        pass
    df_all = load_results()
    d = prepare_table(df_all)
    print(f"{len(d)} cấu hình OK / {len(df_all)}")
    yv = load_valid_y(); te_id = load_test_id()
    steps = [("best", lambda: fig_best_per_family(d)), ("dist", lambda: fig_distribution(d)),
             ("time", lambda: fig_time_tradeoff(d)), ("overfit", lambda: fig_overfit(d)),
             ("sweeps", lambda: fig_sweeps(d)), ("curves", lambda: fig_curves(d)),
             ("roc", lambda: fig_roc_pr(d, yv) if yv is not None else None),
             ("imp", lambda: fig_importance(d)), ("cm", lambda: fig_confusion(d)), ("group", lambda: fig_group_compare(d))]
    for name, fn in steps:
        try:
            fn()
        except Exception as ex:
            import traceback; print(f"  [lỗi đồ thị {name}]", ex); traceback.print_exc()
    ens = None
    try:
        ens = ensemble_section(d, yv, te_id) if yv is not None else None
    except Exception as ex:
        print("  [lỗi ensemble]", ex)
    write_excel(d, df_all, ens)
    write_summary(d, df_all, ens)
    print("Xong phân tích. Thư mục:", RES)


if __name__ == "__main__":
    main()
