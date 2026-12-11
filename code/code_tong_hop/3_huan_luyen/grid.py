"""
Lưới siêu tham số cho chủ đề Trees, Forests, Bagging, Boosting.

Thiết kế: với mỗi họ mô hình có 1 cấu hình "gốc" (BASE). Sau đó
  * QUÉT TỪNG THAM SỐ (one-factor-at-a-time): đổi 1 siêu tham số, giữ nguyên phần còn lại
    -> vẽ được đồ thị "chỉ số theo giá trị siêu tham số" sạch sẽ, dễ giải thích trong báo cáo.
  * TÌM KIẾM NGẪU NHIÊN (random search, seed cố định) cho các họ mạnh -> tìm mô hình tốt nhất
    và tăng độ đa dạng (thay đổi nhiều tham số cùng lúc).
  * SO SÁNH BỘ ĐẶC TRƯNG: 24 biến gốc vs 48 biến (có đặc trưng mới).

Mỗi job: {id, family, variant, tag, sweep_param, sweep_value, params, early_stop, feature_set, curve, est_min}
  est_min = ước lượng số phút trên CPU Kaggle 4 nhân (chỉ để chia việc, không cần chính xác).

Chạy:  python grid.py      -> in thống kê lưới
"""
import json, math, random
from collections import OrderedDict

N_TR = 560_000


def _key(v):
    return json.dumps(v, sort_keys=True, default=str)


class Grid:
    def __init__(self):
        self.jobs = OrderedDict()

    def add(self, family, params, tag, sweep_param=None, sweep_value=None, variant="", early_stop=None,
            feature_set="full48", curve=False, est=1.0):
        sig = _key([family, params, early_stop, feature_set])
        x = sweep_value
        if sig in self.jobs:  # cấu hình trùng (VD: giá trị gốc nằm trong lưới quét) -> chỉ thêm nhãn
            j = self.jobs[sig]
            if tag not in j["xs"]:
                j["also_tags"].append(tag)
            j["xs"][tag] = x
            if curve: j["curve"] = True
            return
        self.jobs[sig] = dict(family=family, variant=variant, tag=tag, sweep_param=sweep_param,
                              sweep_value=sweep_value, params=params, early_stop=early_stop,
                              feature_set=feature_set, curve=curve, est_min=round(est, 2), also_tags=[],
                              xs={tag: x})

    def sweep(self, family, base, param, values, est_fn, default="__none__", **kw):
        """Quét 1 tham số. `default`: giá trị mặc định của thư viện khi base KHÔNG đặt tham số này
        -> khi v == default thì dùng nguyên base (tránh chạy trùng)."""
        for v in values:
            p = dict(base)
            if not (param not in base and v == default):
                p[param] = v
            self.add(family, p, tag=f"{family}:{param}", sweep_param=param, sweep_value=v,
                     est=est_fn(p), **kw)

    def finalize(self):
        out = []
        prefix = {"DecisionTree": "DT", "RandomForest": "RF", "ExtraTrees": "ET", "Bagging": "BAG",
                  "AdaBoost": "ADA", "GradientBoosting": "GB", "HistGradientBoosting": "HGB",
                  "XGBoost": "XGB", "XGBoost-RF": "XGBRF", "LightGBM": "LGB", "LightGBM-RF": "LGBRF",
                  "CatBoost": "CAT"}
        cnt = {}
        for j in self.jobs.values():
            pre = prefix[j["family"]]; cnt[pre] = cnt.get(pre, 0) + 1
            j = dict(id=f"{pre}_{cnt[pre]:03d}", **j)
            out.append(j)
        return out


# ------------------------------------------------------------------ ước lượng thời gian (phút)
def _depth_factor(d):
    return 2.5 if d in (None, 0, -1) else min(2.5, max(0.3, d / 8))


def est_tree(p, n_trees=1, frac=1.0, feat_frac=1.0, parallel=True):
    sec = 25 * frac * feat_frac * _depth_factor(p.get("max_depth", p.get("base_max_depth")))
    sec *= n_trees / (3.2 if parallel else 1)
    return (sec * 1.3 + 30) / 60  # + dự đoán/đường cong + overhead


def _ff(mf, n=48):
    if mf in ("sqrt", "auto"): return math.sqrt(n) / n
    if mf == "log2": return math.log2(n) / n
    if mf is None: return 1.0
    return float(mf) if isinstance(mf, float) else mf / n


# ------------------------------------------------------------------ xây lưới
def build_grid():
    G = Grid()

    # ============ 1. CÂY QUYẾT ĐỊNH ĐƠN (CART) ============
    DT = dict(max_depth=8, min_samples_leaf=50, criterion="gini")
    e = lambda p: est_tree(p, feat_frac=_ff(p.get("max_features")), parallel=False)
    G.add("DecisionTree", DT, tag="DecisionTree:base", est=e(DT))
    G.sweep("DecisionTree", dict(DT, min_samples_leaf=1), "max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, None], e)
    G.sweep("DecisionTree", dict(DT, max_depth=None), "min_samples_leaf", [1, 5, 20, 50, 100, 200, 500, 1000, 2000, 5000], e)
    G.sweep("DecisionTree", DT, "criterion", ["gini", "entropy", "log_loss"], e)
    G.sweep("DecisionTree", DT, "class_weight", [None, "balanced", {0: 1, 1: 5}, {0: 1, 1: 20}], e, default=None)
    G.sweep("DecisionTree", dict(DT, max_depth=None, min_samples_leaf=1), "ccp_alpha",
            [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3], e, default=0.0)
    G.sweep("DecisionTree", DT, "max_features", ["sqrt", 0.3, 0.6, None], e, default=None)
    G.sweep("DecisionTree", DT, "max_leaf_nodes", [8, 32, 128, 512, 2048], e)
    G.sweep("DecisionTree", dict(DT, max_depth=None), "min_impurity_decrease", [0.0, 1e-6, 1e-5, 1e-4], e, default=0.0)
    G.add("DecisionTree", dict(DT, splitter="random"), tag="DecisionTree:splitter", sweep_param="splitter",
          sweep_value="random", est=e(DT))
    G.add("DecisionTree", DT, tag="DecisionTree:feature_set", sweep_param="feature_set", sweep_value="base24",
          feature_set="base24", est=e(DT))

    # ============ 2. RANDOM FOREST ============
    RF = dict(n_estimators=300, max_features="sqrt", min_samples_leaf=5, max_samples=0.5, max_depth=None)
    e = lambda p: est_tree(p, p["n_estimators"], (p.get("max_samples") or 1.0) * (0.63 if p.get("bootstrap", True) else 1) / 0.63 * 0.63,
                           _ff(p.get("max_features")) * 1.2)
    G.add("RandomForest", RF, tag="RandomForest:base", est=e(RF), curve=True)
    G.sweep("RandomForest", RF, "n_estimators", [10, 25, 50, 100, 200, 600], e, curve=True)
    G.sweep("RandomForest", RF, "max_features", [1, "log2", "sqrt", 0.25, 0.5, 0.75, 1.0], e, curve=True)
    G.sweep("RandomForest", RF, "max_depth", [3, 6, 10, 14, 20, 30, None], e, curve=True)
    G.sweep("RandomForest", RF, "min_samples_leaf", [1, 2, 5, 20, 50, 200, 1000], e, curve=True)
    G.sweep("RandomForest", RF, "max_samples", [0.02, 0.05, 0.1, 0.3, 0.5, 0.8, None], e, curve=True)
    G.sweep("RandomForest", RF, "class_weight", [None, "balanced", "balanced_subsample"], e, default=None, curve=True)
    G.sweep("RandomForest", RF, "criterion", ["gini", "entropy"], e, default="gini", curve=True)
    G.add("RandomForest", dict(RF, bootstrap=False, max_samples=None), tag="RandomForest:bootstrap",
          sweep_param="bootstrap", sweep_value=False, est=e(dict(RF, max_samples=1.0)) * 1.6, curve=True)
    G.add("RandomForest", RF, tag="RandomForest:feature_set", sweep_param="feature_set", sweep_value="base24",
          feature_set="base24", est=e(RF) * 0.6, curve=True)

    # ============ 3. EXTRA TREES (Extremely Randomized Trees) ============
    ET = dict(n_estimators=300, max_features="sqrt", min_samples_leaf=5, bootstrap=False, max_depth=None)
    e = lambda p: est_tree(p, p["n_estimators"], 0.35, _ff(p.get("max_features")))
    G.add("ExtraTrees", ET, tag="ExtraTrees:base", est=e(ET), curve=True)
    G.sweep("ExtraTrees", ET, "n_estimators", [25, 100, 600], e, curve=True)
    G.sweep("ExtraTrees", ET, "max_features", ["log2", "sqrt", 0.5, 1.0], e, curve=True)
    G.sweep("ExtraTrees", ET, "min_samples_leaf", [1, 5, 20, 100, 500], e, curve=True)
    G.sweep("ExtraTrees", ET, "max_depth", [8, 16, None], e, curve=True)
    G.sweep("ExtraTrees", ET, "class_weight", [None, "balanced"], e, default=None, curve=True)
    G.add("ExtraTrees", dict(ET, bootstrap=True, max_samples=0.5), tag="ExtraTrees:bootstrap",
          sweep_param="bootstrap", sweep_value=True, est=e(ET) * 0.6, curve=True)

    # ============ 4. BAGGING (cây CART làm base estimator) ============
    BG = dict(n_estimators=100, max_samples=0.3, max_features=1.0, bootstrap=True, bootstrap_features=False,
              base_max_depth=None, base_min_samples_leaf=5)
    e = lambda p: est_tree({"max_depth": p["base_max_depth"]}, p["n_estimators"], p["max_samples"] * 0.8,
                           p["max_features"])
    G.add("Bagging", BG, tag="Bagging:base", est=e(BG), curve=True)
    G.sweep("Bagging", BG, "n_estimators", [5, 10, 25, 50, 200], e, curve=True)
    G.sweep("Bagging", BG, "max_samples", [0.02, 0.05, 0.1, 0.3, 0.6, 1.0], e, curve=True)
    G.sweep("Bagging", BG, "max_features", [0.2, 0.4, 0.6, 0.8, 1.0], e, curve=True)
    G.sweep("Bagging", BG, "base_max_depth", [2, 4, 8, 12, 16, None], e, curve=True)
    G.sweep("Bagging", BG, "base_min_samples_leaf", [1, 5, 20, 100, 500], e, curve=True)
    G.add("Bagging", dict(BG, bootstrap=False), tag="Bagging:bootstrap", sweep_param="bootstrap",
          sweep_value=False, est=e(BG), curve=True)  # Pasting
    G.add("Bagging", dict(BG, bootstrap_features=True, max_features=0.6), tag="Bagging:bootstrap_features",
          sweep_param="bootstrap_features", sweep_value=True, est=e(BG) * 0.6, curve=True)
    G.add("Bagging", dict(BG, base_class_weight="balanced"), tag="Bagging:base_class_weight",
          sweep_param="base_class_weight", sweep_value="balanced", est=e(BG), curve=True)
    G.add("Bagging", dict(BG, max_samples=1.0, base_max_depth=None, base_min_samples_leaf=1, n_estimators=50),
          tag="Bagging:classic", sweep_param="classic", sweep_value="full bootstrap, full trees",
          est=e(dict(BG, max_samples=1.0, n_estimators=50)) * 1.2, curve=True)

    # ============ 5. ADABOOST (SAMME) ============
    AD = dict(n_estimators=300, learning_rate=0.5, base_max_depth=2)
    e = lambda p: (p["n_estimators"] * 25 * _depth_factor(p["base_max_depth"]) * 0.35 * 1.3 + 60) / 60
    G.add("AdaBoost", AD, tag="AdaBoost:base", est=e(AD), curve=True)
    G.sweep("AdaBoost", AD, "n_estimators", [25, 100, 600], e, curve=True)
    G.sweep("AdaBoost", AD, "learning_rate", [0.05, 0.1, 0.3, 0.5, 1.0, 2.0], e, curve=True)
    G.sweep("AdaBoost", AD, "base_max_depth", [1, 2, 3, 4, 6, 8], e, curve=True)
    G.add("AdaBoost", dict(AD, base_class_weight="balanced"), tag="AdaBoost:base_class_weight",
          sweep_param="base_class_weight", sweep_value="balanced", est=e(AD), curve=True)

    # ============ 6. GRADIENT BOOSTING (sklearn, thuật toán gốc của Friedman) ============
    GB = dict(n_estimators=300, learning_rate=0.1, max_depth=3, subsample=0.5, max_features=None)
    e = lambda p: (p["n_estimators"] * 25 * _depth_factor(p["max_depth"]) * 0.45 * p["subsample"] *
                   _ff(p.get("max_features")) * 1.3 + 60) / 60
    G.add("GradientBoosting", GB, tag="GradientBoosting:base", est=e(GB), curve=True)
    G.sweep("GradientBoosting", GB, "n_estimators", [50, 150, 800], e, curve=True)
    G.sweep("GradientBoosting", GB, "learning_rate", [0.02, 0.05, 0.1, 0.3, 0.6, 1.0], e, curve=True)
    G.sweep("GradientBoosting", GB, "max_depth", [1, 2, 3, 5, 7], e, curve=True)
    G.sweep("GradientBoosting", GB, "subsample", [0.1, 0.3, 0.5, 0.8, 1.0], e, curve=True)
    G.sweep("GradientBoosting", GB, "max_features", ["sqrt", 0.3, 0.6, None], e, curve=True)
    G.sweep("GradientBoosting", GB, "min_samples_leaf", [1, 50, 500], e, default=1, curve=True)
    G.add("GradientBoosting", dict(GB, loss="exponential"), tag="GradientBoosting:loss", sweep_param="loss",
          sweep_value="exponential", est=e(GB), curve=True)

    # ============ 7. HIST GRADIENT BOOSTING (sklearn, kiểu LightGBM) ============
    HG = dict(max_iter=3000, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0,
              early_stopping=True, n_iter_no_change=100, validation_fraction=0.1, native_cat=True)
    e = lambda p: min(20, 1.5 * (0.05 / p["learning_rate"]) ** 0.8 * max(0.6, p["max_leaf_nodes"] / 31) ** 0.5) + 0.5
    G.add("HistGradientBoosting", HG, tag="HistGradientBoosting:base", est=e(HG), curve=True)
    G.sweep("HistGradientBoosting", HG, "learning_rate", [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], e, curve=True)
    G.sweep("HistGradientBoosting", HG, "max_leaf_nodes", [4, 8, 15, 31, 63, 127, 255], e, curve=True)
    G.sweep("HistGradientBoosting", HG, "max_depth", [2, 3, 4, 6, 10, None], e, default=None, curve=True)
    G.sweep("HistGradientBoosting", HG, "min_samples_leaf", [1, 20, 100, 500, 2000, 10000], e, curve=True)
    G.sweep("HistGradientBoosting", HG, "l2_regularization", [0.0, 0.1, 1.0, 10.0, 100.0], e, curve=True)
    G.sweep("HistGradientBoosting", HG, "max_features", [0.2, 0.5, 0.8, 1.0], e, default=1.0, curve=True)
    G.sweep("HistGradientBoosting", HG, "max_bins", [15, 63, 255], e, default=255, curve=True)
    G.sweep("HistGradientBoosting", HG, "class_weight", [None, "balanced"], e, default=None, curve=True)
    G.sweep("HistGradientBoosting", HG, "native_cat", [True, False], e, curve=True)
    G.add("HistGradientBoosting", dict(HG, early_stopping=False, max_iter=1500), tag="HistGradientBoosting:early_stopping",
          sweep_param="early_stopping", sweep_value=False, est=6, curve=True)
    G.add("HistGradientBoosting", HG, tag="HistGradientBoosting:feature_set", sweep_param="feature_set",
          sweep_value="base24", feature_set="base24", est=e(HG), curve=True)

    # ============ 8. XGBOOST ============
    XG = dict(n_estimators=5000, learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0, max_bin=256)
    ES = 100
    e = lambda p: min(25, 2.0 * (0.05 / p["learning_rate"]) ** 0.85 * (1.25 ** ((p.get("max_depth") or 8) - 6))) + 0.7
    xs = lambda prm, vals, d="__none__": G.sweep("XGBoost", XG, prm, vals, e, default=d, early_stop=ES, curve=True)
    G.add("XGBoost", XG, tag="XGBoost:base", early_stop=ES, est=e(XG), curve=True)
    xs("learning_rate", [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.6])
    xs("max_depth", [1, 2, 3, 4, 6, 8, 10, 12])
    xs("min_child_weight", [0.1, 1, 5, 20, 100, 500])
    xs("subsample", [0.3, 0.5, 0.8, 1.0])
    xs("colsample_bytree", [0.2, 0.4, 0.6, 0.8, 1.0])
    xs("gamma", [0.0, 0.5, 2.0, 10.0])
    xs("reg_lambda", [0.0, 1.0, 10.0, 100.0])
    xs("reg_alpha", [0.0, 1.0, 10.0])
    xs("scale_pos_weight", [1.0, 3.0, 7.7, 20.0, 58.9], 1.0)
    xs("max_bin", [32, 256, 1024])
    G.add("XGBoost", dict(XG, grow_policy="lossguide", max_depth=0, max_leaves=63), tag="XGBoost:grow_policy",
          sweep_param="grow_policy", sweep_value="lossguide (63 lá)", early_stop=ES, est=3, curve=True)
    G.add("XGBoost", dict(XG, native_cat=True), tag="XGBoost:native_cat", sweep_param="native_cat",
          sweep_value=True, early_stop=ES, est=e(XG), curve=True)
    G.add("XGBoost", dict(XG, n_estimators=400, learning_rate=0.1, booster="dart", rate_drop=0.1, skip_drop=0.5),
          tag="XGBoost:booster", sweep_param="booster", sweep_value="dart", est=25, curve=False)
    G.add("XGBoost", dict(XG, n_estimators=2000), tag="XGBoost:early_stopping", sweep_param="early_stopping",
          sweep_value="tắt (2000 vòng)", est=8, curve=True)
    G.add("XGBoost", XG, tag="XGBoost:feature_set", sweep_param="feature_set", sweep_value="base24",
          feature_set="base24", early_stop=ES, est=e(XG) * 0.6, curve=True)
    XR = dict(n_estimators=300, max_depth=12, subsample=0.6, colsample_bynode=0.6, learning_rate=1.0)
    er = lambda p: 2 + p["n_estimators"] / 100 * (1.4 ** ((p["max_depth"] or 12) - 8)) * 0.7
    G.add("XGBoost-RF", XR, tag="XGBoost-RF:base", est=er(XR), curve=False)
    G.sweep("XGBoost-RF", XR, "max_depth", [6, 8, 12, 16], er, curve=False)
    G.sweep("XGBoost-RF", XR, "colsample_bynode", [0.2, 0.6, 1.0], er, curve=False)

    # ============ 9. LIGHTGBM ============
    LG = dict(n_estimators=10000, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=0.0, reg_alpha=0.0)
    e = lambda p: min(20, 1.0 * (0.05 / p["learning_rate"]) ** 0.85 * max(0.5, p["num_leaves"] / 31) ** 0.6) + 0.5
    ls = lambda prm, vals, d="__none__": G.sweep("LightGBM", LG, prm, vals, e, default=d, early_stop=ES, curve=True)
    G.add("LightGBM", LG, tag="LightGBM:base", early_stop=ES, est=e(LG), curve=True)
    ls("learning_rate", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ls("num_leaves", [3, 7, 15, 31, 63, 127, 255, 511])
    ls("max_depth", [2, 3, 4, 6, 8, -1])
    ls("min_child_samples", [5, 20, 100, 500, 2000, 10000])
    ls("subsample", [0.3, 0.5, 0.8, 1.0])
    ls("colsample_bytree", [0.2, 0.4, 0.6, 0.8, 1.0])
    ls("reg_lambda", [0.0, 1.0, 10.0, 100.0])
    ls("reg_alpha", [0.0, 1.0, 10.0])
    ls("min_split_gain", [0.0, 0.1, 1.0], 0.0)
    ls("scale_pos_weight", [1.0, 3.0, 7.7, 20.0, 58.9], 1.0)
    ls("max_bin", [31, 255, 1023], 255)
    ls("path_smooth", [0.0, 10.0, 100.0], 0.0)
    for name, p in [("goss", dict(LG, data_sample_strategy="goss", subsample=1.0, subsample_freq=0)),
                    ("extra_trees", dict(LG, extra_trees=True)),
                    ("is_unbalance", dict(LG, is_unbalance=True)),
                    ("native_cat", dict(LG, native_cat=True))]:
        G.add("LightGBM", p, tag=f"LightGBM:{name}", sweep_param=name, sweep_value=True, early_stop=ES, est=e(LG) * 1.2, curve=True)
    G.add("LightGBM", dict(LG, boosting_type="dart", n_estimators=500, learning_rate=0.1, drop_rate=0.1),
          tag="LightGBM:boosting_type", sweep_param="boosting_type", sweep_value="dart", est=12, curve=True)
    G.add("LightGBM", dict(LG, n_estimators=3000), tag="LightGBM:early_stopping", sweep_param="early_stopping",
          sweep_value="tắt (3000 vòng)", est=4, curve=True)
    G.add("LightGBM", LG, tag="LightGBM:feature_set", sweep_param="feature_set", sweep_value="base24",
          feature_set="base24", early_stop=ES, est=e(LG) * 0.6, curve=True)
    LR = dict(boosting_type="rf", n_estimators=300, num_leaves=255, subsample=0.6, subsample_freq=1,
              colsample_bytree=0.6, min_child_samples=20)
    er = lambda p: 1 + p["n_estimators"] / 100 * max(0.3, p["num_leaves"] / 255)
    G.add("LightGBM-RF", LR, tag="LightGBM-RF:base", est=er(LR), curve=True)
    G.sweep("LightGBM-RF", LR, "num_leaves", [31, 255, 2047], er, curve=True)
    G.sweep("LightGBM-RF", LR, "colsample_bytree", [0.2, 0.6, 1.0], er, curve=True)

    # ============ 10. CATBOOST ============
    CB = dict(iterations=5000, learning_rate=0.08, depth=6, l2_leaf_reg=3.0, border_count=254, native_cat=True)
    e = lambda p: min(30, 3.0 * (0.08 / p["learning_rate"]) ** 0.85 * (1.5 ** (p.get("depth", 6) - 6))) + 1
    cs = lambda prm, vals, d="__none__": G.sweep("CatBoost", CB, prm, vals, e, default=d, early_stop=ES, curve=True)
    G.add("CatBoost", CB, tag="CatBoost:base", early_stop=ES, est=e(CB), curve=True)
    cs("learning_rate", [0.02, 0.04, 0.08, 0.15, 0.3])
    cs("depth", [2, 4, 6, 8, 10])
    cs("l2_leaf_reg", [0.3, 1.0, 3.0, 10.0, 30.0])
    cs("border_count", [32, 128, 254])
    cs("random_strength", [0.0, 1.0, 5.0], 1.0)
    cs("auto_class_weights", [None, "SqrtBalanced", "Balanced"], None)
    cs("native_cat", [True, False])
    for name, p in [("Depthwise", dict(CB, grow_policy="Depthwise", min_data_in_leaf=50)),
                    ("Lossguide", dict(CB, grow_policy="Lossguide", max_leaves=63, min_data_in_leaf=50))]:
        G.add("CatBoost", p, tag="CatBoost:grow_policy", sweep_param="grow_policy", sweep_value=name,
              early_stop=ES, est=e(CB) * 2, curve=True)
    for name, p in [("Bayesian (t=1)", dict(CB, bootstrap_type="Bayesian", bagging_temperature=1.0)),
                    ("Bernoulli (0.7)", dict(CB, bootstrap_type="Bernoulli", subsample=0.7)),
                    ("MVS (0.7)", dict(CB, bootstrap_type="MVS", subsample=0.7)),
                    ("No", dict(CB, bootstrap_type="No"))]:
        G.add("CatBoost", p, tag="CatBoost:bootstrap_type", sweep_param="bootstrap_type", sweep_value=name,
              early_stop=ES, est=e(CB), curve=True)
    G.add("CatBoost", CB, tag="CatBoost:feature_set", sweep_param="feature_set", sweep_value="base24",
          feature_set="base24", early_stop=ES, est=e(CB) * 0.6, curve=True)

    # ============ 11. TÌM KIẾM NGẪU NHIÊN ============
    rng = random.Random(2024)
    lu = lambda a, b: round(math.exp(rng.uniform(math.log(a), math.log(b))), 4)
    for i in range(15):
        p = dict(LG, learning_rate=lu(0.01, 0.1), num_leaves=rng.choice([15, 31, 63, 127, 255]),
                 min_child_samples=rng.choice([10, 20, 50, 100, 300, 1000]), subsample=rng.choice([0.5, 0.7, 0.85, 1.0]),
                 colsample_bytree=rng.choice([0.3, 0.5, 0.7, 0.9]), reg_lambda=rng.choice([0, 0.5, 2, 5, 20, 50]),
                 reg_alpha=rng.choice([0, 0.1, 1, 5]), min_split_gain=rng.choice([0, 0, 0.05, 0.2]))
        G.add("LightGBM", p, tag="LightGBM:random", variant="random", early_stop=ES, est=e(p), curve=True)
    for i in range(15):
        p = dict(XG, learning_rate=lu(0.01, 0.1), max_depth=rng.choice([3, 4, 5, 6, 7, 8, 10]),
                 min_child_weight=rng.choice([1, 3, 10, 30, 100]), subsample=rng.choice([0.5, 0.7, 0.85, 1.0]),
                 colsample_bytree=rng.choice([0.3, 0.5, 0.7, 0.9]), reg_lambda=rng.choice([0.5, 1, 5, 20, 50]),
                 reg_alpha=rng.choice([0, 0.1, 1, 5]), gamma=rng.choice([0, 0, 0.1, 1]))
        G.add("XGBoost", p, tag="XGBoost:random", variant="random", early_stop=ES, est=e(p), curve=True)
    for i in range(10):
        p = dict(CB, learning_rate=lu(0.03, 0.15), depth=rng.choice([4, 5, 6, 7, 8]),
                 l2_leaf_reg=rng.choice([1, 3, 5, 10, 20]), random_strength=rng.choice([0.5, 1, 2, 5]),
                 bootstrap_type="Bernoulli", subsample=rng.choice([0.6, 0.8, 1.0]))
        G.add("CatBoost", p, tag="CatBoost:random", variant="random", early_stop=ES, est=e(p), curve=True)
    for i in range(10):
        p = dict(HG, learning_rate=lu(0.02, 0.15), max_leaf_nodes=rng.choice([15, 31, 63, 127]),
                 min_samples_leaf=rng.choice([20, 50, 200, 1000]), l2_regularization=rng.choice([0, 0.5, 2, 10, 50]),
                 max_features=rng.choice([0.5, 0.7, 1.0]))
        G.add("HistGradientBoosting", p, tag="HistGradientBoosting:random", variant="random", est=e(p), curve=True)
    for i in range(6):
        p = dict(RF, n_estimators=300, max_features=rng.choice(["sqrt", 0.2, 0.35, 0.5]),
                 min_samples_leaf=rng.choice([1, 3, 10, 30]), max_samples=rng.choice([0.2, 0.4, 0.7]),
                 max_depth=rng.choice([None, 20, 30]), class_weight=rng.choice([None, "balanced_subsample"]))
        G.add("RandomForest", p, tag="RandomForest:random", variant="random", est=est_tree(
            p, 300, p["max_samples"], _ff(p["max_features"]) * 1.2), curve=True)

    return G.finalize()


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = build_grid()
    from collections import Counter
    c = Counter(j["family"] for j in jobs); t = Counter()
    for j in jobs: t[j["family"]] += j["est_min"]
    for f in c: print(f"{f:22s} {c[f]:4d} jobs  ~{t[f]/60:5.1f} giờ CPU")
    print("TỔNG", len(jobs), "jobs, ~%.1f giờ (ước lượng)" % (sum(t.values()) / 60))
