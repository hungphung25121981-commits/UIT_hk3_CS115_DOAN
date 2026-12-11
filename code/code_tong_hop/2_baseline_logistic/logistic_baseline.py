"""
Baseline Logistic Regression để so sánh với các mô hình cây.

Hai bộ dữ liệu, CÙNG cách chia train/valid với preprocessing.py
(train_test_split(test_size=0.2, stratify=is_fraud, random_state=42)):
  1. Dữ liệu GỐC (train.csv): chỉ làm tối thiểu để LR chạy được
     - bỏ id, boolean -> 0/1, one-hot 5 biến phân loại, StandardScaler cho biến số.
  2. Dữ liệu ĐÃ XỬ LÝ (data_clean/*_clean.parquet, 48 biến, có 24 đặc trưng mới):
     - 5 biến phân loại đang ở dạng mã thứ tự (ordinal) -> one-hot (LR không hiểu thứ tự giả),
       còn lại StandardScaler.
Mỗi bộ chạy 2 cấu hình: class_weight=None và class_weight="balanced".
Mọi thống kê (scaler, danh mục one-hot) chỉ học trên phần train.

Chạy:  python logistic_baseline.py      (sau preprocessing.py)
Kết quả: reports/lr_baseline.json
"""
from pathlib import Path
import json, os, time, sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             precision_recall_curve, f1_score, precision_score, recall_score)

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
SEED, T = 42, "is_fraud"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

# ---------------------------------------------------------------- dữ liệu gốc
raw = pd.read_csv(ROOT / "train.csv")
tr_raw, va_raw = train_test_split(raw, test_size=0.2, stratify=raw[T], random_state=SEED)
def prep_raw(d):
    d = d.drop(columns=["id"]).copy()
    d[BOOL] = d[BOOL].astype(int)
    return d.drop(columns=T), d[T].astype(int).values
Xr_tr, yr_tr = prep_raw(tr_raw)
Xr_va, yr_va = prep_raw(va_raw)

# ---------------------------------------------------------------- dữ liệu đã xử lý
tr = pd.read_parquet(ROOT / "data_clean/train_clean.parquet")
va = pd.read_parquet(ROOT / "data_clean/valid_clean.parquet")
Xc_tr, yc_tr = tr.drop(columns=T), tr[T].astype(int).values
Xc_va, yc_va = va.drop(columns=T), va[T].astype(int).values

# kiểm tra hai bộ có cùng các dòng valid (cùng thứ tự) -> so sánh công bằng
same_split = bool(np.array_equal(yr_va, yc_va) and
                  np.allclose(Xr_va["amount_usd"].values, Xc_va["amount_usd"].values, atol=1e-2))
print("Cùng tập valid với data đã xử lý:", same_split, flush=True)

def pipeline(X, cw):
    num = [c for c in X.columns if c not in CAT]
    ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                            ("num", StandardScaler(), num)])
    return make_pipeline(ct, LogisticRegression(max_iter=2000, C=1.0, class_weight=cw))

def metrics(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.nanargmax(f1s)); t = float(thr[i]); yhat = (p >= t).astype(int)
    y05 = (p >= 0.5).astype(int)
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "log_loss": round(log_loss(y, p), 4),
            "best_f1": round(f1_score(y, yhat), 4), "best_f1_threshold": round(t, 4),
            "precision_at_best": round(precision_score(y, yhat), 4),
            "recall_at_best": round(recall_score(y, yhat), 4),
            "f1_at_0.5": round(f1_score(y, y05, zero_division=0), 4),
            "precision_at_0.5": round(precision_score(y, y05, zero_division=0), 4),
            "recall_at_0.5": round(recall_score(y, y05), 4)}

res = []
for data_name, (Xtr, ytr, Xva, yva) in {
        "Gốc (chưa xử lý)": (Xr_tr, yr_tr, Xr_va, yr_va),
        "Đã xử lý (48 biến)": (Xc_tr, yc_tr, Xc_va, yc_va)}.items():
    for cw in [None, "balanced"]:
        t0 = time.time()
        m = pipeline(Xtr, cw).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]
        r = {"data": data_name, "n_raw_features": Xtr.shape[1],
             "n_model_features": int(m[-1].coef_.shape[1]),
             "class_weight": cw or "none", **metrics(yva, p),
             "train_roc_auc": round(roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]), 4),
             "seconds": round(time.time() - t0, 1)}
        if cw is None:
            names = m[0].get_feature_names_out()
            coef = pd.Series(m[-1].coef_[0], index=names)
            r["top_coef"] = coef.reindex(coef.abs().sort_values(ascending=False).index)[:12].round(3).to_dict()
        res.append(r); print({k: v for k, v in r.items() if k != "top_coef"}, flush=True)

out = {"split": "train_test_split(test_size=0.2, stratify=is_fraud, random_state=42)",
       "same_valid_rows_as_clean_data": same_split,
       "n_train": len(ytr), "n_valid": len(yva), "fraud_rate_valid": round(float(yva.mean()), 4),
       "results": res}
(ROOT / "reports").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "reports/lr_baseline.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
