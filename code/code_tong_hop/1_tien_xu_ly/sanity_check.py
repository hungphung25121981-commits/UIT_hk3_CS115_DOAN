"""
Kiểm tra nhanh dữ liệu đã tiền xử lý bằng 4 họ mô hình cây (không tinh chỉnh siêu tham số).
Mục đích: xác nhận pipeline không lỗi, không rò rỉ (AUC không ~1.0), và đo tác dụng của
đặc trưng mới + class_weight. Kết quả ghi vào reports/sanity_check.json.
Chạy:  python sanity_check.py   (sau preprocessing.py)
"""
from pathlib import Path
import json, os, time, sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, BaggingClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import roc_auc_score, average_precision_score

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
tr = pd.read_parquet(ROOT / "data_clean/train_clean.parquet")
va = pd.read_parquet(ROOT / "data_clean/valid_clean.parquet")
T = "is_fraud"
from features import FEATURE_DOC
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
NEW = list(FEATURE_DOC)
BASE = [c for c in tr.columns if c != T and c not in NEW]
GA = [c for c in NEW if FEATURE_DOC[c][0] == "A"]
GBC = [c for c in NEW if FEATURE_DOC[c][0] in "BC"]
GD = [c for c in NEW if FEATURE_DOC[c][0] == "D"]
FEATURE_SETS = [
    ("Gốc (24 biến)", BASE),
    ("+ 2 đặc trưng bản đầu", BASE + ["n_risk_flags", "amount_to_balance"]),
    ("+ nhóm A (theo dòng)", BASE + GA),
    ("+ nhóm A, B, C", BASE + GA + GBC),
    ("+ tất cả (A, B, C, D)", BASE + NEW),
]

def models():
    return {
        "DecisionTree (max_depth=8)": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42),
        "Bagging (50 cây, depth 10)": BaggingClassifier(DecisionTreeClassifier(max_depth=10, min_samples_leaf=20),
                                                       n_estimators=50, max_samples=0.3, n_jobs=-1, random_state=42),
        "RandomForest (200 cây)": RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                                         max_samples=0.3, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                               categorical_features=CAT, random_state=42),
    }

res = []
for feat_name, feats in FEATURE_SETS:
    for name, m in models().items():
        t = time.time()
        m.fit(tr[feats], tr[T])
        p = m.predict_proba(va[feats])[:, 1]
        res.append({"features": feat_name, "n_features": len(feats), "model": name,
                    "roc_auc": round(roc_auc_score(va[T], p), 4),
                    "pr_auc": round(average_precision_score(va[T], p), 4),
                    "seconds": round(time.time() - t, 1)})
        print(res[-1], flush=True)
        if feat_name.startswith("+ tất cả") and name.startswith("RandomForest"):
            imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
            json.dump(imp.round(5).to_dict(), open(ROOT / "reports/rf_importance.json", "w", encoding="utf-8"), indent=2)

json.dump(res, open(ROOT / "reports/sanity_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
