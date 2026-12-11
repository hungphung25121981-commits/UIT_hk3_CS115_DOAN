"""
Tiền xử lý dữ liệu giao dịch thẻ (phát hiện gian lận) cho các mô hình dạng cây:
DecisionTree, RandomForest, Bagging, Boosting.

Chạy:  python preprocessing.py
Đầu vào : train.csv, test.csv (cùng thư mục)
Đầu ra  : data_clean/  (train/valid/test đã xử lý, .parquet và .csv, encoders.json)
          figures/     (biểu đồ EDA)
          reports/stats.json (số liệu trước/sau để đưa vào báo cáo)
"""
from pathlib import Path
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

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
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
OUT = ROOT / "data_clean"; OUT.mkdir(exist_ok=True)
REP = ROOT / "reports"; REP.mkdir(exist_ok=True)
SEED = 42
TARGET = "is_fraud"

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})
C_OK, C_FR = "#4C78A8", "#E45756"

NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
       "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

stats = {}

# ---------------------------------------------------------------- 1. Đọc dữ liệu
train = pd.read_csv(ROOT / "train.csv")
test = pd.read_csv(ROOT / "test.csv")
stats["shape_train_raw"] = list(train.shape)
stats["shape_test_raw"] = list(test.shape)
stats["memory_mb_raw"] = round(train.memory_usage(deep=True).sum() / 2**20, 1)

# ---------------------------------------------------------------- 2. Kiểm tra chất lượng
stats["missing_train"] = int(train.isna().sum().sum())
stats["missing_test"] = int(test.isna().sum().sum())
stats["dup_rows"] = int(train.drop(columns="id").duplicated().sum())
stats["dup_features_conflict"] = int(
    train.drop(columns=["id", TARGET]).duplicated(keep=False).sum())
stats["id_overlap"] = int(len(set(train.id) & set(test.id)))
stats["target_values"] = sorted(train[TARGET].unique().tolist())
vc = train[TARGET].value_counts()
stats["n_fraud"], stats["n_ok"] = int(vc[1.0]), int(vc[0.0])
stats["fraud_rate"] = float(train[TARGET].mean())
stats["unseen_categories_test"] = {
    c: sorted(set(test[c]) - set(train[c])) for c in CAT}
stats["negative_values"] = {c: int((train[c] < 0).sum()) for c in NUM}

# Mô tả số liệu thô
desc = train[NUM].describe().T
desc["skew"] = train[NUM].skew()
stats["describe_raw"] = desc.round(3).reset_index().rename(columns={"index": "feature"}).to_dict("records")

# Ngoại lai theo IQR
out = {}
for c in NUM:
    q1, q3 = train[c].quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (train[c] < lo) | (train[c] > hi)
    out[c] = {"pct": round(100 * mask.mean(), 2),
              "fraud_rate_out": round(100 * train.loc[mask, TARGET].mean(), 2) if mask.any() else None,
              "fraud_rate_in": round(100 * train.loc[~mask, TARGET].mean(), 2)}
stats["outliers_iqr"] = out

# AUC đơn biến (để phát hiện leakage: AUC ~ 1 là đáng ngờ; id ~ 0.5 là vô nghĩa)
y = train[TARGET]
uni = {c: roc_auc_score(y, train[c]) for c in NUM + ["id"]}
for c in BOOL:
    uni[c] = roc_auc_score(y, train[c].astype(int))
for c in CAT:  # mã hoá bằng tỉ lệ fraud của nhóm (chỉ dùng để đo, không dùng làm feature)
    uni[c] = roc_auc_score(y, train.groupby(c)[TARGET].transform("mean"))
uni = {k: round(max(v, 1 - v), 4) for k, v in uni.items()}
stats["univariate_auc"] = dict(sorted(uni.items(), key=lambda kv: -kv[1]))

# Fraud rate theo nhóm
stats["rate_bool"] = {c: train.groupby(c)[TARGET].mean().round(4).rename(str).to_dict() for c in BOOL}
stats["rate_cat"] = {c: train.groupby(c)[TARGET].agg(["mean", "size"]).round(4)
                     .sort_values("mean", ascending=False).reset_index().values.tolist() for c in CAT}
stats["rate_cvv"] = train.groupby("cvv_retry_count")[TARGET].agg(["mean", "size"]).round(4).reset_index().values.tolist()

# Lệch phân phối train/test
stats["drift_mean"] = {c: [round(train[c].mean(), 3), round(test[c].mean(), 3)] for c in NUM}
# Tính nhất quán logic channel vs device (ví dụ: channel ATM nhưng thiết bị iPhone)
atm_bad = (train.loc[train.channel == "ATM", "device_type"] != "ATM Machine").mean()
stats["channel_device_inconsistent_atm"] = round(100 * atm_bad, 2)

# ---------------------------------------------------------------- 3. Biểu đồ EDA
def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.close()

# 3.1 phân phối nhãn
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(["Hợp lệ (0)", "Gian lận (1)"], [stats["n_ok"], stats["n_fraud"]], color=[C_OK, C_FR])
for i, v in enumerate([stats["n_ok"], stats["n_fraud"]]):
    ax.text(i, v, f"{v:,}\n({100*v/len(train):.2f}%)", ha="center", va="bottom")
ax.set_ylabel("Số giao dịch"); ax.set_title("Phân phối biến mục tiêu is_fraud")
ax.set_ylim(0, stats["n_ok"] * 1.18)
save("01_target.png")

# 3.2 histogram biến số theo lớp (mật độ)
fig, axes = plt.subplots(4, 3, figsize=(11, 11))
for ax, c in zip(axes.ravel(), [c for c in NUM if c not in ("cvv_retry_count",)]):
    logx = c in ("amount_usd", "account_balance_usd")
    data0, data1 = train.loc[y == 0, c], train.loc[y == 1, c]
    if logx:
        bins = np.logspace(np.log10(train[c].min()), np.log10(train[c].max()), 50); ax.set_xscale("log")
    elif train[c].dtype.kind == "i":
        bins = np.arange(train[c].min() - .5, train[c].max() + 1.5, 1)
    else:
        bins = 50
    ax.hist(data0, bins=bins, density=True, alpha=.55, color=C_OK, label="Hợp lệ")
    ax.hist(data1, bins=bins, density=True, alpha=.55, color=C_FR, label="Gian lận")
    ax.set_title(c + (" (thang log)" if logx else ""), fontsize=9)
axes[0, 0].legend(fontsize=8)
save("02_numeric_by_class.png")

# 3.3 boxplot ngoại lai
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, c in zip(axes, ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]):
    ax.boxplot([train.loc[y == 0, c], train.loc[y == 1, c]], tick_labels=["0", "1"],
               flierprops=dict(markersize=1.5, alpha=.3))
    ax.set_title(c, fontsize=9)
    if c in ("amount_usd", "account_balance_usd"): ax.set_yscale("log")
save("03_boxplots.png")

# 3.4 fraud rate theo biến phân loại
fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
for ax, c in zip(axes.ravel(), CAT + ["cvv_retry_count"]):
    g = train.groupby(c)[TARGET].mean().sort_values()
    ax.barh(g.index.astype(str), 100 * g.values, color=C_FR)
    ax.axvline(100 * stats["fraud_rate"], color="k", ls="--", lw=.8)
    ax.set_title(c, fontsize=9); ax.set_xlabel("Tỉ lệ gian lận (%)", fontsize=8); ax.tick_params(labelsize=8)
save("04_rate_categorical.png")

# 3.5 fraud rate theo biến boolean
fig, ax = plt.subplots(figsize=(8, 3.5))
xs = np.arange(len(BOOL)); w = .38
f0 = [100 * train.loc[~train[c], TARGET].mean() for c in BOOL]
f1 = [100 * train.loc[train[c], TARGET].mean() for c in BOOL]
ax.bar(xs - w/2, f0, w, label="False", color=C_OK); ax.bar(xs + w/2, f1, w, label="True", color=C_FR)
ax.set_xticks(xs, [c.replace("_", "\n", 2) for c in BOOL], fontsize=7.5)
ax.set_ylabel("Tỉ lệ gian lận (%)"); ax.legend(); ax.set_title("Tỉ lệ gian lận theo các cờ nhị phân")
save("05_rate_boolean.png")

# 3.6 ma trận tương quan (Spearman)
# Chỉ vẽ nửa dưới (bỏ đường chéo = 1 để không lấn át màu), thang màu theo |ρ| lớn nhất ngoài đường chéo
# và nén căn bậc hai để các tương quan nhỏ (0,1–0,2) vẫn hiện rõ.
from matplotlib.colors import FuncNorm
cols = NUM + BOOL + [TARGET]
corr = train[cols].astype(float).corr(method="spearman")
n = len(cols)
lower = np.tril(np.ones((n, n), dtype=bool), k=-1)
vmax = float(np.ceil(corr.values[lower].__abs__().max() * 10) / 10)
sq = lambda x: np.sign(x) * np.sqrt(np.abs(x))
sq_inv = lambda x: np.sign(x) * x ** 2
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(np.where(lower, corr.values, np.nan), cmap="RdBu_r",
               norm=FuncNorm((sq, sq_inv), vmin=-vmax, vmax=vmax))
ax.set_xticks(range(n), cols, rotation=90, fontsize=7); ax.set_yticks(range(n), cols, fontsize=7)
ax.set_xticks(np.arange(-.5, n), minor=True); ax.set_yticks(np.arange(-.5, n), minor=True)
ax.grid(which="minor", color="white", linewidth=0.8); ax.tick_params(which="minor", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
for i in range(n):
    for j in range(i):
        v = corr.iloc[i, j]
        if abs(v) >= .05:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(v) >= 0.35 * vmax else "#111111")
tk = [t for t in [-0.6, -0.4, -0.2, -0.1, 0, 0.1, 0.2, 0.4, 0.6] if abs(t) <= vmax]
cb = plt.colorbar(im, fraction=.04, ticks=tk); cb.set_label("ρ Spearman (thang nén căn bậc hai)")
ax.set_title(f"Tương quan Spearman (nửa dưới; thang màu ±{vmax:.1f}; ghi số khi |ρ| ≥ 0,05)".replace("±0.", "±0,"))
save("06_corr.png")
off = corr.where(~np.eye(len(cols), dtype=bool)).abs().stack().sort_values(ascending=False)
stats["top_corr_pairs"] = [[a, b, round(float(corr.loc[a, b]), 3)] for (a, b) in off.index[:12:2]]

# 3.7 AUC đơn biến
fig, ax = plt.subplots(figsize=(7, 7))
items = list(stats["univariate_auc"].items())[::-1]
ax.barh([k for k, _ in items], [v for _, v in items],
        color=["#999" if k == "id" else C_OK for k, _ in items])
ax.axvline(.5, color="k", lw=.8, ls="--"); ax.set_xlim(.45, .8)
ax.set_xlabel("ROC-AUC đơn biến (max(AUC, 1-AUC))"); ax.tick_params(labelsize=8)
ax.set_title("Sức phân biệt của từng biến")
save("07_univariate_auc.png")

# 3.8 train vs test
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, c in zip(axes.ravel(), ["amount_usd", "velocity_score", "merchant_risk_score",
                               "customer_age", "hours_since_last_txn", "account_balance_usd"]):
    logx = c in ("amount_usd", "account_balance_usd")
    bins = np.logspace(np.log10(train[c].min()), np.log10(train[c].max()), 50) if logx else 50
    ax.hist(train[c], bins=bins, density=True, histtype="step", lw=1.4, label="train", color=C_OK)
    ax.hist(test[c], bins=bins, density=True, histtype="step", lw=1.4, label="test", color="#F58518")
    if logx: ax.set_xscale("log")
    ax.set_title(c, fontsize=9)
axes[0, 0].legend(fontsize=8)
save("08_train_vs_test.png")

# ---------------------------------------------------------------- 4. Tiền xử lý
from features import FeatureBuilder, FEATURE_DOC, DROPPED_DOC

def preprocess(df: pd.DataFrame, cat_maps: dict, fe: FeatureBuilder, oof: bool) -> pd.DataFrame:
    d = df.copy()
    # 4.1 bỏ cột định danh: id không mang thông tin (AUC ~ 0.5), giữ lại riêng cho test để nộp bài
    d = d.drop(columns=["id"])
    # 4.2 boolean -> 0/1
    for c in BOOL:
        d[c] = d[c].astype("int8")
    # 4.3 phân loại -> mã số nguyên (ordinal). Danh mục học từ TRAIN; giá trị lạ -> -1
    for c in CAT:
        d[c] = d[c].map(cat_maps[c]).fillna(-1).astype("int16")
    # 4.4 ép kiểu nhỏ gọn
    for c in NUM:
        d[c] = d[c].astype("float32") if df[c].dtype.kind == "f" else d[c].astype("int16")
    # 4.5 đặc trưng mới (xem features.py). Thống kê học trên train; target encoding out-of-fold cho train
    d = pd.concat([d, fe.transform(df, oof=oof)], axis=1)
    if TARGET in d:
        d[TARGET] = d.pop(TARGET).astype("int8")  # đưa nhãn về cột cuối
    return d

# danh mục sắp theo tần suất trong train (0 = phổ biến nhất)
cat_maps = {c: {k: i for i, k in enumerate(train[c].value_counts().index)} for c in CAT}

# 4.6 chia train/valid TRƯỚC khi học bất kỳ thống kê nào -> chống leakage
tr_raw, va_raw = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
fe = FeatureBuilder(smoothing=50, n_folds=5, seed=SEED).fit(tr_raw)   # chỉ thấy train
tr = preprocess(tr_raw, cat_maps, fe, oof=True)
va = preprocess(va_raw, cat_maps, fe, oof=False)
te = preprocess(test, cat_maps, fe, oof=False)
te.insert(0, "id", test["id"].values)  # giữ id cho file submission

stats["split"] = {"train": [len(tr), float(tr[TARGET].mean())],
                  "valid": [len(va), float(va[TARGET].mean())],
                  "test": [len(te), None]}
stats["features_final"] = [c for c in tr.columns if c != TARGET]
stats["memory_mb_clean"] = round(
    (tr.memory_usage(deep=True).sum() + va.memory_usage(deep=True).sum()) / 2**20, 1)
def _auc(y, x):
    a = roc_auc_score(y, x); return round(max(a, 1 - a), 4)
stats["new_feature_auc"] = {c: {"group": FEATURE_DOC[c][0], "formula": FEATURE_DOC[c][1],
                                "auc_train": _auc(tr[TARGET], tr[c]), "auc_valid": _auc(va[TARGET], va[c])}
                            for c in FEATURE_DOC}
stats["dropped_features"] = DROPPED_DOC
stats["rate_n_risk_flags"] = tr.groupby("n_risk_flags")[TARGET].agg(["mean", "size"]).round(4).reset_index().values.tolist()
stats["dtypes_clean"] = tr.dtypes.astype(str).value_counts().to_dict()
stats["cat_maps"] = cat_maps
stats["scale_pos_weight"] = round((tr[TARGET] == 0).sum() / (tr[TARGET] == 1).sum(), 2)

# ---------------------------------------------------------------- 5. Lưu
for name, d in [("train", tr), ("valid", va), ("test", te)]:
    d.to_parquet(OUT / f"{name}_clean.parquet", index=False)
    d.to_csv(OUT / f"{name}_clean.csv", index=False)
json.dump({"categorical_mapping": cat_maps, "boolean_columns": BOOL,
           "engineered": {c: {"group": g, "formula": f} for c, (g, f) in FEATURE_DOC.items()},
           "engineered_tried_and_dropped": DROPPED_DOC,
           "target_encoding": {"smoothing": fe.m, "prior": fe.prior,
                               "tables": {k: v.round(6).to_dict() for k, v in fe.te.items()}},
           "dropped": ["id"], "target": TARGET, "seed": SEED},
          open(OUT / "encoders.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

json.dump(stats, open(REP / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
print("Xong. Train", tr.shape, "Valid", va.shape, "Test", te.shape)
