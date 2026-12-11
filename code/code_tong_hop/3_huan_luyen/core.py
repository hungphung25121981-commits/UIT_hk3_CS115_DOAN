# ==== core.py : dùng chung cho kernel Kaggle (được ghép vào script) và cho máy local ====
# Xây mô hình từ (family, params), tính chỉ số đánh giá, đường cong theo số cây (staged).
import time, json, math, gc, os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TARGET = "is_fraud"
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
N_BASE = 24  # 24 biến gốc nằm ở đầu file parquet; 24 biến sau là đặc trưng mới
SEED = 42
NTHREADS = int(os.environ.get("NTHREADS", os.cpu_count() or 4))


# ----------------------------------------------------------------- chỉ số
def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def _ap(y, p):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, p)


def metrics(y, p, boot=100, seed=SEED):
    from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss, brier_score_loss,
                                 precision_recall_curve, roc_curve, f1_score, precision_score,
                                 recall_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef)
    y = np.asarray(y).astype(int); p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    prec, rec, thr = precision_recall_curve(y, p)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.nanargmax(f1s)); t = float(thr[i]); yb = (p >= t).astype(int); y5 = (p >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    out = {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
        "best_f1": f1_score(y, yb), "best_threshold": t,
        "precision_best": precision_score(y, yb, zero_division=0), "recall_best": recall_score(y, yb),
        "mcc_best": matthews_corrcoef(y, yb), "bal_acc_best": balanced_accuracy_score(y, yb),
        "f1_05": f1_score(y, y5, zero_division=0), "precision_05": precision_score(y, y5, zero_division=0),
        "recall_05": recall_score(y, y5), "accuracy_05": accuracy_score(y, y5),
        "tpr_at_fpr1": float(np.interp(0.01, fpr, tpr)),
        "tp_best": int(((yb == 1) & (y == 1)).sum()), "fp_best": int(((yb == 1) & (y == 0)).sum()),
        "fn_best": int(((yb == 0) & (y == 1)).sum()), "tn_best": int(((yb == 0) & (y == 0)).sum()),
    }
    if os.environ.get("SMOKE") == "1":
        boot = min(boot, 5)
    if boot:  # khoảng tin cậy 95% bằng bootstrap
        rng = np.random.default_rng(seed); n = len(y); ra, pa = [], []
        for _ in range(boot):
            idx = rng.integers(0, n, n)
            ra.append(roc_auc_score(y[idx], p[idx])); pa.append(average_precision_score(y[idx], p[idx]))
        out.update(roc_auc_lo=np.percentile(ra, 2.5), roc_auc_hi=np.percentile(ra, 97.5),
                   pr_auc_lo=np.percentile(pa, 2.5), pr_auc_hi=np.percentile(pa, 97.5))
    return {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


# ----------------------------------------------------------------- dữ liệu
def find_data():
    import glob
    for root in ["/kaggle/input", os.environ.get("CS115_DATA", ""), "data_clean", "../data_clean"]:
        if root and os.path.isdir(root):
            hits = glob.glob(os.path.join(root, "**", "train_clean.parquet"), recursive=True)
            if hits:
                return os.path.dirname(hits[0])
    raise FileNotFoundError("Không tìm thấy train_clean.parquet")


def load_data():
    d = find_data()
    tr = pd.read_parquet(os.path.join(d, "train_clean.parquet"))
    va = pd.read_parquet(os.path.join(d, "valid_clean.parquet"))
    te = pd.read_parquet(os.path.join(d, "test_clean.parquet"))
    if os.environ.get("SMOKE") == "1":  # chạy thử nhanh: lấy mẫu nhỏ
        tr = tr.sample(40_000, random_state=SEED); va = va.sample(20_000, random_state=SEED)
        te = te.head(2_000)
    feats = [c for c in tr.columns if c != TARGET]
    Xtr = tr[feats].astype(np.float32); ytr = tr[TARGET].astype(int).values
    Xva = va[feats].astype(np.float32); yva = va[TARGET].astype(int).values
    Xte = te[feats].astype(np.float32); te_id = te["id"].values
    # tập early-stopping: 10% của train (phân tầng) -> valid KHÔNG bao giờ dùng để chọn số vòng
    rng = np.random.default_rng(SEED)
    es = np.zeros(len(ytr), bool)
    for cls in (0, 1):
        idx = np.where(ytr == cls)[0]
        es[rng.choice(idx, int(round(0.1 * len(idx))), replace=False)] = True
    # mẫu con 100k của train để đo AUC trên train (độ quá khớp)
    sub = rng.choice(len(ytr), min(100_000, len(ytr)), replace=False)
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, te_id=te_id, es=es, sub=sub, feats=feats)


# ----------------------------------------------------------------- xây mô hình
def _sk_ge(major, minor):
    import sklearn
    v = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    return v >= (major, minor)


def build(family, P):
    """Trả về (model, fit_kind). P là dict siêu tham số (đã có tiền tố cho base estimator)."""
    P = dict(P)
    for k in ("class_weight", "base_class_weight"):  # JSON biến khoá {0:1,1:5} thành chuỗi -> đổi lại int
        if isinstance(P.get(k), dict):
            P[k] = {int(a): b for a, b in P[k].items()}
    if family == "DecisionTree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=SEED, **P), "sk"
    if family == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=SEED, n_jobs=NTHREADS, **P), "sk"
    if family == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(random_state=SEED, n_jobs=NTHREADS, **P), "sk"
    if family == "Bagging":
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import BaggingClassifier
        base = DecisionTreeClassifier(max_depth=P.pop("base_max_depth", None),
                                      min_samples_leaf=P.pop("base_min_samples_leaf", 1),
                                      class_weight=P.pop("base_class_weight", None), random_state=SEED)
        return BaggingClassifier(base, random_state=SEED, n_jobs=NTHREADS, **P), "sk"
    if family == "AdaBoost":
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import AdaBoostClassifier
        base = DecisionTreeClassifier(max_depth=P.pop("base_max_depth", 1),
                                      class_weight=P.pop("base_class_weight", None), random_state=SEED)
        kw = {} if _sk_ge(1, 6) else {"algorithm": "SAMME"}
        return AdaBoostClassifier(base, random_state=SEED, **kw, **P), "sk"
    if family == "GradientBoosting":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=SEED, **P), "sk"
    if family == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        native = P.pop("native_cat", True)
        return HistGradientBoostingClassifier(random_state=SEED, categorical_features="__CAT__" if native else None,
                                              **P), "hgb"
    if family in ("XGBoost", "XGBoost-RF"):
        import xgboost as xgb
        native = P.pop("native_cat", False)
        cls = xgb.XGBRFClassifier if family == "XGBoost-RF" else xgb.XGBClassifier
        m = cls(tree_method="hist", n_jobs=NTHREADS, random_state=SEED, eval_metric="logloss",
                enable_categorical=native, **P)
        m._native_cat = native
        return m, "xgb"
    if family in ("LightGBM", "LightGBM-RF"):
        import lightgbm as lgb
        native = P.pop("native_cat", False)
        m = lgb.LGBMClassifier(random_state=SEED, n_jobs=NTHREADS, verbose=-1, **P)
        m._native_cat = native
        return m, "lgb"
    if family == "CatBoost":
        from catboost import CatBoostClassifier
        native = P.pop("native_cat", True)
        m = CatBoostClassifier(random_seed=SEED, thread_count=NTHREADS, verbose=0,
                               allow_writing_files=False, **P)
        m._native_cat = native
        return m, "cat"
    raise ValueError(family)


N_CAT_LEVELS = {"merchant_category": 12, "card_type": 5, "auth_method": 5, "channel": 5, "device_type": 8}


def _as_cat(X):
    # danh mục CỐ ĐỊNH (0..k-1) để mã category giống nhau giữa train/valid/test
    X = X.copy()
    for c in CAT:
        if c in X:
            X[c] = pd.Categorical(X[c].astype(int), categories=list(range(N_CAT_LEVELS[c])))
    return X


def fit_model(model, kind, D, cols, early_stop):
    """Huấn luyện. Trả về (model, info, transform_fn)."""
    Xtr, ytr = D["Xtr"][cols], D["ytr"]
    info = {}
    tf = lambda X: X[cols]
    if kind == "hgb":
        if getattr(model, "categorical_features", None) == "__CAT__":
            model.set_params(categorical_features=[c in CAT for c in cols])
        model.fit(Xtr, ytr)
        info["n_iter"] = int(model.n_iter_)
        return model, info, tf
    if kind == "sk":
        Xn = Xtr.values
        model.fit(Xn, ytr)
        tf = lambda X: X[cols].values
        return model, info, tf
    es = D["es"]
    if kind == "xgb":
        if model._native_cat:
            tf = lambda X: _as_cat(X[cols])
        Xf = tf(D["Xtr"])
        if early_stop:
            model.set_params(early_stopping_rounds=early_stop)
            model.fit(Xf[~es], ytr[~es], eval_set=[(Xf[es], ytr[es])], verbose=False)
            info["best_iteration"] = int(model.best_iteration) + 1
        else:
            model.fit(Xf, ytr, verbose=False)
        return model, info, tf
    if kind == "lgb":
        import lightgbm as lgb
        catf = [c for c in CAT if c in cols] if model._native_cat else "auto"
        if model._native_cat:
            tf = lambda X: X[cols].astype({c: "int32" for c in CAT if c in cols})
            Xtr = tf(D["Xtr"])
        if early_stop:
            model.fit(Xtr[~es], ytr[~es], eval_set=[(Xtr[es], ytr[es])], categorical_feature=catf,
                      callbacks=[lgb.early_stopping(early_stop, verbose=False)])
            info["best_iteration"] = int(model.best_iteration_ or model.n_estimators)
        else:
            model.fit(Xtr, ytr, categorical_feature=catf)
        return model, info, tf
    if kind == "cat":
        catf = [cols.index(c) for c in CAT if c in cols] if model._native_cat else None
        if catf:
            tf = lambda X: X[cols].astype({c: int for c in CAT if c in cols})
        Xf = tf(D["Xtr"])
        if early_stop:
            model.set_params(early_stopping_rounds=early_stop)
            model.fit(Xf[~es], ytr[~es], eval_set=(Xf[es], ytr[es]), cat_features=catf, use_best_model=True)
            info["best_iteration"] = int(model.get_best_iteration()) + 1
        else:
            model.fit(Xf, ytr, cat_features=catf)
        return model, info, tf
    raise ValueError(kind)


def proba(model, X):
    return model.predict_proba(X)[:, 1]


def importances(model, kind, cols):
    try:
        if kind == "xgb":
            g = model.get_booster().get_score(importance_type="gain")
            v = np.array([g.get(c, 0.0) for c in cols])
        elif kind == "lgb":
            v = model.booster_.feature_importance(importance_type="gain").astype(float)
        elif kind == "cat":
            v = np.asarray(model.get_feature_importance(), float)
        elif hasattr(model, "estimators_features_"):  # Bagging: trung bình độ quan trọng các cây con
            v = np.zeros(len(cols))
            for est, f in zip(model.estimators_, model.estimators_features_):
                v[f] += est.feature_importances_
        elif hasattr(model, "feature_importances_"):
            v = np.asarray(model.feature_importances_, float)
        else:
            return None
        v = v / v.sum() if v.sum() > 0 else v
        return {c: round(float(x), 5) for c, x in zip(cols, v)}
    except Exception:
        return None


def family_is_rf(model):
    return type(model).__name__ == "XGBRFClassifier"


def model_size(model, kind):
    try:
        if kind == "sk":
            ests = getattr(model, "estimators_", None)
            if ests is None:
                return {"n_trees": 1, "n_leaves": int(model.get_n_leaves()), "depth": int(model.get_depth())}
            flat = np.ravel(ests)
            return {"n_trees": len(flat), "avg_leaves": float(np.mean([e.tree_.n_leaves for e in flat])),
                    "avg_depth": float(np.mean([e.tree_.max_depth for e in flat]))}
        if kind == "hgb":
            return {"n_trees": int(model.n_iter_)}
        if kind == "xgb":
            b = model.get_booster()
            return {"n_trees": int(b.num_boosted_rounds()) * int(getattr(model, "n_estimators", 1) if family_is_rf(model) else 1)}
        if kind == "lgb":
            return {"n_trees": int(model.booster_.num_trees())}
        if kind == "cat":
            return {"n_trees": int(model.tree_count_)}
    except Exception:
        return {}
    return {}


def _checkpoints(n):
    pts = sorted({int(x) for x in np.unique(np.round(np.geomspace(1, n, 25))) if x >= 1} | {n})
    return pts


def staged_curve(model, kind, family, Xv, yv, Xs, ys):
    """AUC trên valid và train (mẫu con) theo số cây — minh hoạ bias/variance."""
    out = []
    try:
        if kind == "sk" and family in ("RandomForest", "ExtraTrees", "Bagging"):
            ests = model.estimators_
            feats = getattr(model, "estimators_features_", None)
            pv, ps = np.zeros(len(yv)), np.zeros(len(ys))
            pts = set(_checkpoints(len(ests)))
            for i, e in enumerate(ests, 1):
                fv = Xv if feats is None else Xv[:, feats[i - 1]]
                fs = Xs if feats is None else Xs[:, feats[i - 1]]
                pv += e.predict_proba(fv)[:, 1]; ps += e.predict_proba(fs)[:, 1]
                if i in pts:
                    out.append([i, _auc(yv, pv / i), _auc(ys, ps / i)])
        elif kind in ("sk", "hgb") and hasattr(model, "staged_predict_proba"):
            gv, gs = model.staged_predict_proba(Xv), model.staged_predict_proba(Xs)
            pts = None
            for i, (a, b) in enumerate(zip(gv, gs), 1):
                if pts is None:
                    n = getattr(model, "n_iter_", None) or getattr(model, "n_estimators_", None) or len(model.estimators_)
                    pts = set(_checkpoints(int(n)))
                if i in pts:
                    out.append([i, _auc(yv, a[:, 1]), _auc(ys, b[:, 1])])
        elif kind == "xgb":
            n = int(model.get_booster().num_boosted_rounds())
            for k in _checkpoints(n):
                out.append([k, _auc(yv, model.predict_proba(Xv, iteration_range=(0, k))[:, 1]),
                            _auc(ys, model.predict_proba(Xs, iteration_range=(0, k))[:, 1])])
        elif kind == "lgb":
            n = model.booster_.num_trees()
            for k in _checkpoints(n):
                out.append([k, _auc(yv, model.predict_proba(Xv, num_iteration=k)[:, 1]),
                            _auc(ys, model.predict_proba(Xs, num_iteration=k)[:, 1])])
        elif kind == "cat":
            n = model.tree_count_
            for k in _checkpoints(n):
                out.append([k, _auc(yv, model.predict_proba(Xv, ntree_end=k)[:, 1]),
                            _auc(ys, model.predict_proba(Xs, ntree_end=k)[:, 1])])
    except Exception as ex:
        out.append(["error", str(ex)[:200]])
    return [[r[0], round(r[1], 5), round(r[2], 5)] if r[0] != "error" else r for r in out]


def run_job(job, D, want_preds=False):
    """Chạy 1 cấu hình. Trả về dict kết quả (và dự đoán nếu want_preds)."""
    t0 = time.time()
    fam = job["family"]
    cols = D["feats"] if job.get("feature_set", "full48") == "full48" else D["feats"][:N_BASE]
    params = dict(job["params"])
    if os.environ.get("SMOKE") == "1":  # chạy thử: cắt số cây
        for k in ("n_estimators", "iterations", "max_iter"):
            if k in params:
                params[k] = min(params[k], 15)
    model, kind = build(fam, params)
    model, info, tf = fit_model(model, kind, D, cols, job.get("early_stop"))
    fit_s = time.time() - t0
    t1 = time.time()
    Xv = tf(D["Xva"]); pv = proba(model, Xv)
    pred_s = time.time() - t1
    Xs = tf(D["Xtr"].iloc[D["sub"]]); ys = D["ytr"][D["sub"]]
    ps = proba(model, Xs)
    res = {"id": job["id"], "family": fam, "variant": job.get("variant", ""), "tag": job.get("tag", ""),
           "feature_set": job.get("feature_set", "full48"), "n_features": len(cols),
           "params": job["params"], "early_stop": job.get("early_stop"),
           "fit_seconds": round(fit_s, 2), "predict_seconds_valid": round(pred_s, 2),
           **{f"valid_{k}": v for k, v in metrics(D["yva"], pv).items()},
           "train_roc_auc": round(_auc(ys, ps), 6),
           "train_pr_auc": round(float(_ap(ys, ps)), 6),
           **info, **{f"size_{k}": v for k, v in model_size(model, kind).items()},
           "importance": importances(model, kind, cols)}
    if job.get("curve"):
        res["curve"] = staged_curve(model, kind, fam, Xv, D["yva"], Xs, ys)
    res["total_seconds"] = round(time.time() - t0, 2)
    preds = None
    if want_preds:
        preds = {"valid": pv.astype(np.float32), "test": proba(model, tf(D["Xte"])).astype(np.float32)}
    del model; gc.collect()
    return res, preds
