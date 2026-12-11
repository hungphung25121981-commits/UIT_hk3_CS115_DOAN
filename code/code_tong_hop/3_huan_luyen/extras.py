# ==== extras.py : Logistic Regression (baseline) + Voting + Stacking ====
# Chạy SAU run_local.py. Lấy cấu hình tốt nhất (theo PR-AUC valid) của từng họ trong results/all_results.jsonl,
# dựng lại mô hình với số cây cố định (= số vòng early-stopping đã tìm được), rồi ghép:
#   * VotingClassifier(voting="soft")  : trung bình xác suất
#   * StackingClassifier(cv=3)         : mô hình meta học trên dự đoán out-of-fold của train (không đụng valid)
# Kết quả ghi nối tiếp vào results/all_results.jsonl (family = LogisticRegression / Voting / Stacking).
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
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
os.environ.setdefault("CS115_DATA", str(ROOT / "data_clean"))
import core

# [code_tong_hop] Kết quả vẫn ghi vào chỗ cũ: <gốc dự án>/modeling/results (không để lẫn vào thư mục code)
RES = ROOT / "modeling" / "results"; PRED = RES / "preds"; OUT = RES / "all_results.jsonl"


def load_rows():
    return [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]


def best_params(rows, family):
    ok = [r for r in rows if r["family"] == family and r.get("status") == "ok" and r.get("feature_set", "full48") == "full48"]
    if not ok:
        return None, None
    r = max(ok, key=lambda r: r["valid_pr_auc"])
    P = dict(r["params"])
    it = r.get("best_iteration")
    if it:  # cố định số vòng đã chọn bằng early-stopping trên tập ES (không phải valid)
        P["iterations" if family == "CatBoost" else "n_estimators"] = int(it)
    if family == "HistGradientBoosting":
        P["native_cat"] = False
        if r.get("n_iter"):
            P.update(max_iter=int(r["n_iter"]), early_stopping=False)
    if family in ("XGBoost", "LightGBM", "CatBoost"):
        P["native_cat"] = False
    return r["id"], P


def make(family, P):
    m, _ = core.build(family, P)
    for a in ("_native_cat",):
        if hasattr(m, a):
            try: delattr(m, a)
            except Exception: pass
    return m


def lr_pipe(cw=None):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    def build(cols):
        num = [c for c in cols if c not in core.CAT]
        ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), core.CAT), ("num", StandardScaler(), num)])
        return make_pipeline(ct, LogisticRegression(max_iter=2000, C=1.0, class_weight=cw))
    return build


def evaluate(jid, family, model, D, params_desc, tag, variant="", extra=None):
    t0 = time.time()
    model.fit(D["Xtr"], D["ytr"])
    fit_s = time.time() - t0
    t1 = time.time(); pv = model.predict_proba(D["Xva"])[:, 1]; pred_s = time.time() - t1
    ps = model.predict_proba(D["Xtr"].iloc[D["sub"]])[:, 1]; ys = D["ytr"][D["sub"]]
    pt = model.predict_proba(D["Xte"])[:, 1]
    np.save(PRED / f"PRED_{jid}_valid.npy", pv.astype(np.float32))
    np.save(PRED / f"PRED_{jid}_test.npy", pt.astype(np.float16))
    r = {"id": jid, "family": family, "variant": variant, "tag": tag, "feature_set": "full48",
         "n_features": D["Xtr"].shape[1], "params": params_desc, "early_stop": None,
         "fit_seconds": round(fit_s, 2), "predict_seconds_valid": round(pred_s, 2),
         **{f"valid_{k}": v for k, v in core.metrics(D["yva"], pv).items()},
         "train_roc_auc": round(core._auc(ys, ps), 6), "train_pr_auc": round(float(core._ap(ys, ps)), 6),
         "status": "ok", "shard": "local", "sweep_param": None, "sweep_value": None, **(extra or {})}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(jid, family, {k: r[k] for k in ("valid_roc_auc", "valid_pr_auc", "valid_best_f1", "fit_seconds")}, flush=True)


def main():
    rows = load_rows()
    if len(sys.argv) > 1:
        only_ = set(sys.argv[1].split(","))
    done = {r["id"] for r in rows if r.get("status") == "ok"}
    D = core.load_data()
    cols = list(D["Xtr"].columns)
    # 1) Logistic Regression baseline (cùng chỉ số, cùng tập valid)
    for jid, cw in [("LR_001", None), ("LR_002", "balanced")]:
        if jid not in done and (len(sys.argv) < 2 or jid in sys.argv[1]):
            evaluate(jid, "LogisticRegression", lr_pipe(cw)(cols), D,
                     {"C": 1.0, "class_weight": cw, "encoding": "one-hot + StandardScaler"}, "LogisticRegression:class_weight",
                     extra={"sweep_param": "class_weight", "sweep_value": cw or "None"})
    # 2) Ensemble
    fams = ["LightGBM", "XGBoost", "CatBoost", "HistGradientBoosting", "RandomForest", "ExtraTrees"]
    best = {f: best_params(rows, f) for f in fams}
    best = {f: v for f, v in best.items() if v[0]}
    print("Thành phần:", {f: v[0] for f, v in best.items()}, flush=True)
    from sklearn.ensemble import VotingClassifier, StackingClassifier
    from sklearn.linear_model import LogisticRegression
    fast = ["LightGBM", "XGBoost", "HistGradientBoosting"]
    configs = [
        ("VOTE_001", "Voting", "soft: 3 boosting (LGB+XGB+CAT)", ["LightGBM", "XGBoost", "CatBoost"], None),
        ("VOTE_002", "Voting", "soft: boosting + rừng (LGB+XGB+HGB+RF+ET)", fast + ["RandomForest", "ExtraTrees"], None),
        ("VOTE_003", "Voting", "soft: rừng (RF+ET)", ["RandomForest", "ExtraTrees"], None),
        ("STACK_001", "Stacking", "meta=LogReg, cv=3: LGB+XGB+HGB", fast, "lr"),
        ("STACK_002", "Stacking", "meta=LightGBM nhỏ (7 lá, 200 cây), cv=3: LGB+XGB+HGB", fast, "lgb"),
    ]
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for jid, fam, desc, members, meta in configs:
        if jid in done or (only and jid not in only):
            continue
        members = [m for m in members if m in best]
        if len(members) < 2:
            continue
        ests = [(m, make(m, best[m][1])) for m in members]
        try:
            if fam == "Voting":
                model = VotingClassifier(ests, voting="soft", n_jobs=1)
            else:
                if meta == "lgb":
                    import lightgbm as lgb
                    fin = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=200,
                                             random_state=core.SEED, n_jobs=core.NTHREADS, verbose=-1)
                else:
                    fin = LogisticRegression(max_iter=2000)
                model = StackingClassifier(ests, final_estimator=fin, cv=3, stack_method="predict_proba", n_jobs=1)
            evaluate(jid, fam, model, D, {"members": {m: best[m][0] for m in members}, "mô tả": desc},
                     f"{fam}:members", variant="ensemble", extra={"sweep_param": "members", "sweep_value": desc})
        except Exception as ex:
            traceback.print_exc()
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": jid, "family": fam, "params": desc, "status": "error",
                                    "error": f"{type(ex).__name__}: {ex}"}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
