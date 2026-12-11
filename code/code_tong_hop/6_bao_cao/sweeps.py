# Dựng cấu trúc "quét siêu tham số" cho từng họ + vẽ biểu đồ so sánh giữa các giá trị của từng siêu tham số
import json, os, math, collections
import numpy as np, pandas as pd

FAM_ORDER = ["LogisticRegression", "DecisionTree", "Bagging", "RandomForest", "ExtraTrees", "XGBoost-RF", "LightGBM-RF",
             "AdaBoost", "GradientBoosting", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost", "Voting", "Stacking"]
# (cột, nhãn, cao hơn là tốt?)
METRICS = [("pr_auc", "PR-AUC", True), ("roc_auc", "ROC-AUC", True), ("f1_best_threshold", "F1", True),
           ("recall_at_fpr_1pct", "Recall@FPR1%", True), ("overfit_gap_auc", "Gap (train−valid)", False)]
PLOT_METRICS = [("pr_auc", "PR-AUC (chỉ số chọn)", True), ("roc_auc", "ROC-AUC", True), ("f1_best_threshold", "F1 (ngưỡng tối ưu)", True),
                ("recall_at_fpr_1pct", "Recall @ FPR 1%", True), ("overfit_gap_auc", "Gap train − valid", False)]
C_BEST, C_OTHER = "#0b4f9c", "#a9c1e0"      # cột tốt nhất / các cột khác (chỉ số cao = tốt)
C_BEST_G, C_OTHER_G = "#17733a", "#a9d8b8"  # Gap (thấp = tốt)
C_STAR = "#d9480f"                          # giá trị của cấu hình được chọn


def load(res):
    df = pd.read_csv(os.path.join(res, "ket_qua_tat_ca_model.csv")).rename(columns=lambda c: c.replace(".", ""))
    raw = {}
    for l in open(os.path.join(res, "all_results.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l); raw[r["id"]] = r
    for c in ["valid_roc_auc_lo", "valid_roc_auc_hi", "valid_pr_auc_lo", "valid_pr_auc_hi"]:
        df[c] = df.model_id.map(lambda i: raw.get(i, {}).get(c))
    return df.set_index("model_id", drop=False), raw


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)): return "None"
    if isinstance(v, bool): return str(v)
    if isinstance(v, float): return "1.0" if v == 1.0 else f"{v:g}"  # phân biệt 1.0 (tỉ lệ) với 1 (số lượng) của sklearn
    if isinstance(v, dict): return "{" + ",".join(f"{k}:{x}" for k, x in v.items()) + "}"
    return str(v)


def _key(v):
    if v is None: return (2, 0, "")
    if isinstance(v, bool): return (1, 0, str(v))
    if isinstance(v, (int, float)): return (0, float(v), "")
    return (1, 0, str(v))


def build(df, raw):
    """Trả về {family: dict(base=id|None, sweeps=[(param, base_val, [(val, id)])], variants=[(param, val, id)], random=[ids])}"""
    out = {}
    order = collections.OrderedDict()
    for i, r in raw.items():
        f = r["family"]; order.setdefault(f, [])
        t = r.get("tag") or ""
        p = t.split(":", 1)[1] if ":" in t else ""
        if p and p not in ("base", "random") and p not in order[f]: order[f].append(p)
    for f, params in order.items():
        ids = [i for i, r in raw.items() if r["family"] == f and i in df.index]
        base = next((i for i in ids if raw[i].get("tag") == f"{f}:base"), None)
        pts = collections.defaultdict(dict)
        for i in ids:
            r = raw[i]; xs = r.get("xs") or {}
            for t in [r.get("tag")] + list(r.get("also_tags") or []):
                if not t or ":" not in t: continue
                p = t.split(":", 1)[1]
                if p in ("base", "random"): continue
                v = xs.get(t, r.get("sweep_value"))
                pts[p][fmt(v)] = (v, i)
        sweeps, variants = [], []
        bxs = (raw[base].get("xs") or {}) if base else {}
        bp = (raw[base].get("params") or {}) if base else {}
        ctx = {}
        for p in params:
            d = pts.get(p, {})
            if len(d) >= 2 and base and base not in [i for _, i in d.values()]:
                # thêm cấu hình gốc vào dãy quét nếu nó chỉ khác các điểm quét ở đúng tham số p
                i0 = next(iter(d.values()))[1]; p0 = raw[i0].get("params") or {}
                diff = {k for k in set(p0) | set(bp) if k != p and p0.get(k) != bp.get(k)}
                if not diff:
                    v = bp.get(p, "mặc định")
                    if fmt(v) not in d: d[fmt(v)] = (v, base)
            if len(d) >= 2:
                vals = sorted(d.values(), key=lambda x: _key(x[0]))
                sweeps.append((p, bxs.get(f"{f}:{p}"), [(fmt(v), i) for v, i in vals]))
                # bối cảnh: các tham số cố định chung của dãy quét nhưng khác cấu hình gốc
                if base:
                    ps = [raw[i].get("params") or {} for _, i in vals]
                    keys = set().union(*ps) | set(bp)
                    c = []
                    for k in sorted(keys):
                        if k == p: continue
                        vs = {json.dumps(x.get(k), sort_keys=True, default=str) for x in ps}
                        if len(vs) == 1 and ps[0].get(k) != bp.get(k): c.append(f"{k}={fmt(ps[0].get(k))}")
                    if c: ctx[p] = ", ".join(c)
            elif len(d) == 1:
                (v, i), = d.values()
                if i != base: variants.append((p, fmt(v), i))
        rnd = [i for i in ids if raw[i].get("variant") == "random"]
        chosen = df.loc[ids].pr_auc.idxmax() if ids else None
        out[f] = dict(base=base, sweeps=sweeps, variants=variants, random=rnd, ids=ids, chosen=chosen, ctx=ctx)
    return out


def base_label(s, pts):
    return next((v for v, i in pts if i == s["base"]), None)


def chosen_label(s, p, pts, raw):
    """Giá trị của siêu tham số p trong cấu hình được chọn (PR-AUC cao nhất họ)."""
    c = s["chosen"]
    for v, i in pts:
        if i == c: return v
    r = raw.get(c, {}); prm = r.get("params") or {}
    if p == "feature_set": return fmt(r.get("feature_set"))
    if p in prm:
        v = prm[p]; labels = [l for l, _ in pts]
        if fmt(v) in labels: return fmt(v)
        if isinstance(v, (int, float)) and not isinstance(v, bool):  # 1 và 1.0 coi là cùng giá trị (trừ khi cả hai cùng có trong lưới)
            for l, i in pts:
                x = (raw.get(i, {}).get("params") or {}).get(p)
                if isinstance(x, (int, float)) and not isinstance(x, bool) and float(x) == float(v): return l
        return fmt(v)
    return base_label(s, pts) or "mặc định"


def best_idx(vals, higher):
    a = np.array([np.nan if v is None else v for v in vals], dtype=float)
    if np.all(np.isnan(a)): return None
    return int(np.nanargmax(a) if higher else np.nanargmin(a))


def ci_hw(df, ids, k="pr_auc"):
    v = [(df.at[i, f"valid_{k}_hi"] - df.at[i, f"valid_{k}_lo"]) / 2 for i in ids if not pd.isna(df.at[i, f"valid_{k}_hi"])]
    return float(np.mean(v)) if v else np.nan


def sweep_summary(df, f, S, raw):
    """Mỗi siêu tham số -> gốc, giá trị chọn, tốt nhất theo từng chỉ số, chênh lệch PR-AUC, mức ảnh hưởng."""
    rows = []
    s = S[f]
    for p, bval, pts in s["sweeps"]:
        ids = [i for _, i in pts]; labels = [v for v, _ in pts]
        rec = dict(param=p, base=base_label(s, pts) or "–", chosen=chosen_label(s, p, pts, raw) or "–", n=len(pts),
                   values=labels)
        for k, lab, hi in METRICS:
            vals = [df.at[i, k] for i in ids]; b = best_idx(vals, hi)
            rec[k] = (labels[b], vals[b]) if b is not None else ("–", None)
        pr = np.array([df.at[i, "pr_auc"] for i in ids], dtype=float)
        rec["spread"] = float(np.nanmax(pr) - np.nanmin(pr)); rec["hw"] = ci_hw(df, ids)
        srt = np.sort(pr[~np.isnan(pr)])[::-1]
        rec["gap2"] = float(srt[0] - srt[1]) if len(srt) > 1 else np.nan  # tốt nhất hơn hạng 2 bao nhiêu
        hw = rec["hw"]
        if np.isnan(hw): rec["effect"] = "–"
        elif rec["spread"] > 2 * hw: rec["effect"] = "mạnh"
        elif rec["spread"] > hw: rec["effect"] = "vừa"
        else: rec["effect"] = "yếu"
        picks = [rec[k][0] for k, _, h in METRICS[:4]]
        rec["agree"] = sum(1 for x in picks if x == rec["chosen"])
        rec["ctx"] = s.get("ctx", {}).get(p, "")
        ch = rec["chosen"]; bl, bv = rec["pr_auc"]
        if ch in labels:
            pc = df.at[ids[labels.index(ch)], "pr_auc"]; rec["d_chosen"] = float(bv - pc)
            if ch == bl: rec["verdict"], rec["vcode"] = "✓ tốt nhất", "best"
            elif not np.isnan(hw) and bv - pc <= hw: rec["verdict"], rec["vcode"] = f"≈ ngang (kém {bv - pc:.4f})", "tie"
            else: rec["verdict"], rec["vcode"] = f"{bl} tốt hơn (+{bv - pc:.4f})", "worse"
        else:
            rec["d_chosen"] = np.nan
            rec["verdict"] = (f"dùng mặc định; lưới tốt nhất: {bl}" if ch == "mặc định" else f"từ tìm ngẫu nhiên; lưới tốt nhất: {bl}")
            rec["vcode"] = "off"
        rows.append(rec)
    return rows


# ------------------------------------------------------------------ vẽ
def family_blocks(f, S, raw):
    """Danh sách khối vẽ: (tên hàng, nhãn, ids, nhãn gốc, nhãn được chọn)."""
    s = S[f]; blocks = []
    for p, bval, pts in s["sweeps"]:
        blocks.append((p, [v for v, _ in pts], [i for _, i in pts], base_label(s, pts), chosen_label(s, p, pts, raw)))
    if s["variants"] and s["base"]:
        labs = ["gốc"] + [f"{p}={v}" for p, v, _ in s["variants"]]
        ids = [s["base"]] + [i for _, _, i in s["variants"]]
        ch = next((l for l, i in zip(labs, ids) if i == s["chosen"]), None)
        blocks.append(("biến thể khác", labs, ids, "gốc", ch))
    return blocks


SHORT = {"soft: 3 boosting (LGB+XGB+CAT)": "LGB+XGB+CAT", "soft: boosting + rừng (LGB+XGB+HGB+RF+ET)": "LGB+XGB+HGB+RF+ET",
         "soft: rừng (RF+ET)": "RF+ET", "meta=LightGBM nhỏ (7 lá, 200 cây), cv=3: LGB+XGB+HGB": "meta LightGBM nhỏ",
         "meta=LogReg, cv=3: LGB+XGB+HGB": "meta LogReg", "classic=full bootstrap, full trees": "classic (bootstrap đủ, cây đủ)"}


def _short(l):
    return SHORT.get(l, l)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "xtick.color": "#333333", "ytick.color": "#333333"})
    return plt


def plot_family(df, f, S, raw, outdir, max_rows=4):
    plt = _plt()
    from matplotlib.patches import Patch
    s = S[f]; blocks = family_blocks(f, S, raw)
    files = []
    nparts = (len(blocks) + max_rows - 1) // max_rows
    for part in range(nparts):
        chunk = blocks[part * max_rows:(part + 1) * max_rows]
        mlen = max(len(_short(l)) + 2 for b in chunk for l in b[1])
        lab_h = 0.034 * mlen if mlen > 6 else 0.2
        H = len(chunk) * (1.45 + lab_h) + 0.8 + (0.5 if len(chunk) == 1 else 0)
        fig, axes = plt.subplots(len(chunk), len(PLOT_METRICS), figsize=(13, H), squeeze=False)
        for r, (p, labels, ids, bl, cl) in enumerate(chunk):
            for c, (k, lab, hi) in enumerate(PLOT_METRICS):
                ax = axes[r][c]
                vals = np.array([df.at[i, k] for i in ids], dtype=float)
                b = best_idx(list(vals), hi)
                good, light = (C_BEST, C_OTHER) if hi else (C_BEST_G, C_OTHER_G)
                x = np.arange(len(vals))
                ax.bar(x, vals, color=[good if j == b else light for j in range(len(vals))],
                       edgecolor=["#111111" if l == bl else "none" for l in labels],
                       linestyle="--", linewidth=1.0, width=0.74, zorder=2)
                lo = hi_ = None
                if k in ("roc_auc", "pr_auc"):
                    lo = np.array([df.at[i, f"valid_{k}_lo"] for i in ids], dtype=float)
                    hi_ = np.array([df.at[i, f"valid_{k}_hi"] for i in ids], dtype=float)
                    ok = ~np.isnan(lo)
                    if ok.any():
                        ax.errorbar(x[ok], vals[ok], yerr=[vals[ok] - lo[ok], hi_[ok] - vals[ok]], fmt="none", ecolor="#444444",
                                    elinewidth=0.6, capsize=1.6, alpha=0.7, zorder=3)
                    else: lo = hi_ = None
                v_ok = vals[~np.isnan(vals)]
                if len(v_ok):
                    mn, mx = v_ok.min(), v_ok.max()
                    if lo is not None: mn = min(mn, np.nanmin(lo)); mx = max(mx, np.nanmax(hi_))
                    rg = max(mx - mn, 1e-4)
                    if k == "overfit_gap_auc": ax.set_ylim(min(0, mn - 0.1 * rg), mx + 0.3 * rg)
                    else: ax.set_ylim(max(0, mn - 0.15 * rg), mx + 0.32 * rg)
                if b is not None:
                    ytop = hi_[b] if (hi_ is not None and not np.isnan(hi_[b])) else vals[b]
                    ax.annotate(f"{vals[b]:.4f}", (b, ytop), xytext=(0, 2), textcoords="offset points", ha="center",
                                va="bottom", fontsize=6.6, fontweight="bold", color="#111111")
                tl = [("★ " if l == cl else "") + _short(l) for l in labels]
                rot = 35 if (max(len(l) for l in tl) > 4 or len(tl) > 6) else 0
                ax.set_xticks(x, tl, rotation=rot, ha="right" if rot else "center", fontsize=6.3,
                              rotation_mode="anchor" if rot else "default")
                for t, l in zip(ax.get_xticklabels(), labels):
                    if l == cl: t.set_color(C_STAR); t.set_fontweight("bold")
                ax.tick_params(axis="y", labelsize=6.2); ax.grid(axis="y", alpha=.3, zorder=0)
                if r == 0: ax.set_title(lab + ("" if hi else " (thấp = tốt)"), fontsize=8.2, fontweight="bold")
                if c == 0: ax.set_ylabel(p, fontsize=8.2, fontweight="bold")
        ttl = f"{f}: so sánh các giá trị của từng siêu tham số" + (f" (phần {part + 1}/{nparts})" if nparts > 1 else "")
        fig.suptitle(ttl, fontsize=10.5, fontweight="bold", x=0.01, ha="left", y=0.995)
        leg = [Patch(facecolor=C_BEST, label="giá trị tốt nhất theo chỉ số của cột"),
               Patch(facecolor=C_OTHER, label="các giá trị khác"),
               Patch(facecolor="white", edgecolor="#111111", linestyle="--", label="cấu hình gốc"),
               Patch(facecolor="white", edgecolor="white", label=f"★ = giá trị trong cấu hình được chọn ({s['chosen']})")]
        fig.legend(handles=leg, loc="upper right", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.995, 1.0))
        plt.tight_layout(rect=(0, 0, 1, 0.965 if len(chunk) > 1 else 0.93))
        fn = os.path.join(outdir, f"S_{f}_{part + 1}.png")
        plt.savefig(fn, dpi=150); plt.close(); files.append(fn)
    return files


def metric_rank(df):
    fams = [f for f in FAM_ORDER if f in set(df.family)]
    M = pd.DataFrame(index=fams, columns=[m[1] for m in METRICS], dtype=float); V = M.copy(); I = M.astype(object)
    for k, lab, hi in METRICS:
        g = df.groupby("family")[k]
        v = (g.max() if hi else g.min()).reindex(fams); idx = (g.idxmax() if hi else g.idxmin()).reindex(fams)
        V[lab] = v; M[lab] = v.rank(ascending=not hi, method="min"); I[lab] = idx
    return M, V, I


def plot_metric_rank(df, outdir):
    """Heatmap thứ hạng các họ theo từng chỉ số (giá trị tốt nhất của họ theo chính chỉ số đó). Một tông màu: hạng 1 đậm nhất."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    M, V, I = metric_rank(df); n = len(M)
    cmap = LinearSegmentedColormap.from_list("rank", ["#08306b", "#2f6fb3", "#8db8de", "#e8f0f8"])
    fig, ax = plt.subplots(figsize=(9, 6.4))
    im = ax.imshow(M.values, cmap=cmap, vmin=1, vmax=n, aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, fontsize=8.5); ax.set_yticks(range(n), M.index, fontsize=8.5)
    ax.xaxis.tick_top()
    for i in range(n):
        for j in range(M.shape[1]):
            rk = int(M.iat[i, j])
            ax.text(j, i, f"#{rk}  {V.iat[i, j]:.4f}\n{I.iat[i, j]}", ha="center", va="center", fontsize=6.6,
                    color="white" if rk <= n * 0.55 else "#111111", fontweight="bold" if rk == 1 else "normal")
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = plt.colorbar(im, fraction=.035, ticks=[1, 5, 10, n]); cb.set_label("Hạng (1 = tốt nhất)"); cb.ax.invert_yaxis()
    ax.set_title("Thứ hạng các họ theo từng chỉ số: ô ghi hạng, giá trị và mã cấu hình tốt nhất của họ theo chỉ số đó\n"
                 "(Gap: thấp = tốt). Đổi cột là thấy họ nào lên/xuống hạng và cấu hình tốt nhất có đổi không.", fontsize=9, pad=28)
    plt.tight_layout(); fn = os.path.join(outdir, "R_metric_rank.png"); plt.savefig(fn, dpi=150); plt.close()
    return fn


def plot_importance(df, raw, outdir):
    plt = _plt()
    from matplotlib.colors import PowerNorm, LinearSegmentedColormap
    best = df.loc[df.groupby("family").pr_auc.idxmax()]
    cols = {}
    for r in best.itertuples():
        imp = raw.get(r.model_id, {}).get("importance")
        if isinstance(imp, dict) and imp:
            s = pd.Series(imp, dtype=float).clip(lower=0)
            if s.sum() > 0: cols[r.family] = 100 * s / s.sum()
    if not cols: return None
    fams = [f for f in FAM_ORDER if f in cols]
    M = pd.DataFrame({f: cols[f] for f in fams}).fillna(0)
    M = M.loc[M.mean(axis=1).sort_values(ascending=False).index[:25]]
    vmax = float(M.values.max())
    cmap = LinearSegmentedColormap.from_list("imp", ["#fff3e6", "#fdae6b", "#e6550d", "#a63603", "#5a1a00"])
    fig, ax = plt.subplots(figsize=(10, 8.6))
    im = ax.imshow(M.values, cmap=cmap, norm=PowerNorm(gamma=0.5, vmin=0, vmax=vmax), aspect="auto")
    ax.set_xticks(range(len(fams)), fams, rotation=40, ha="right", fontsize=8); ax.set_yticks(range(len(M)), M.index, fontsize=7.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=6.2,
                        color="white" if (v / vmax) ** 0.5 > 0.5 else "#111111")
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, len(M)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    plt.colorbar(im, fraction=.03, label="% độ quan trọng (thang căn bậc hai để thấy rõ cả giá trị nhỏ)")
    ax.set_title("Độ quan trọng của 25 biến hàng đầu (%, mỗi cột cộng lại = 100), mô hình tốt nhất mỗi họ", fontsize=9.5)
    plt.tight_layout(); fn = os.path.join(outdir, "R_feature_importance.png"); plt.savefig(fn, dpi=150); plt.close()
    return fn


# ------------------------------------------------------------------ biểu đồ đường cho siêu tham số quan trọng
def _isnum(l):
    try: float(l); return True
    except (TypeError, ValueError): return False


def important_params(df, f, S, raw, k=4):
    """Các siêu tham số có thứ tự (>= 3 giá trị số), xếp theo chênh lệch PR-AUC giữa các giá trị, lấy k cái ảnh hưởng mạnh nhất."""
    rows = sweep_summary(df, f, S, raw)
    cand = [r for r in rows if sum(_isnum(v) for v in r["values"]) >= 3]
    cand.sort(key=lambda r: -r["spread"])
    return [r["param"] for r in cand[:k]]


LINE_C = {"pr_auc": "#257de0", "f1_best_threshold": "#00a383", "recall_at_fpr_1pct": "#6a4ce2", "roc_auc": "#257de0"}


def _xpos(labels, val):
    """Vị trí (theo chỉ số) của một giá trị số nằm ngoài lưới, nội suy log nếu các giá trị dương."""
    nums = [(j, float(l)) for j, l in enumerate(labels) if _isnum(l)]
    v = float(val)
    if not nums: return None
    if v <= nums[0][1]: return nums[0][0] - 0.35
    if v >= nums[-1][1]: return nums[-1][0] + 0.35
    for (j0, a), (j1, b) in zip(nums, nums[1:]):
        if a <= v <= b:
            if a > 0 and b > 0: t = (np.log(v) - np.log(a)) / (np.log(b) - np.log(a))
            else: t = (v - a) / (b - a) if b != a else 0
            return j0 + t * (j1 - j0)
    return None


def plot_lines(df, f, S, raw, outdir, k=4):
    """Mỗi cột: 1 siêu tham số quan trọng. Hàng trên: PR-AUC, F1, Recall@FPR1% theo giá trị; hàng dưới: ROC-AUC."""
    params = important_params(df, f, S, raw, k)
    if not params: return None, []
    plt = _plt()
    from matplotlib.lines import Line2D
    s = S[f]; sw = {p: pts for p, _, pts in s["sweeps"]}
    n = len(params)
    fig, axes = plt.subplots(2, n, figsize=(3.25 * n + 0.6, 5.6), squeeze=False, gridspec_kw={"height_ratios": [1.35, 1]})
    for c, p in enumerate(params):
        pts = sw[p]; labels = [v for v, _ in pts]; ids = [i for _, i in pts]
        cl = chosen_label(s, p, pts, raw)
        num_idx = [j for j, l in enumerate(labels) if _isnum(l)]
        oth_idx = [j for j, l in enumerate(labels) if not _isnum(l)]
        x = np.array([float(j) for j in range(len(labels))])
        for j in oth_idx: x[j] += 0.4  # giá trị không phải số (None, sqrt...) đặt riêng ở cuối
        for r_, mets in enumerate([["pr_auc", "f1_best_threshold", "recall_at_fpr_1pct"], ["roc_auc"]]):
            ax = axes[r_][c]; allv = []
            for k_ in mets:
                y = np.array([df.at[i, k_] for i in ids], dtype=float); allv += list(y[~np.isnan(y)])
                col = LINE_C[k_]; lw = 2.2 if k_ in ("pr_auc", "roc_auc") else 1.5
                if k_ in ("pr_auc", "roc_auc"):
                    lo = np.array([df.at[i, f"valid_{k_}_lo"] for i in ids], dtype=float)
                    hi_ = np.array([df.at[i, f"valid_{k_}_hi"] for i in ids], dtype=float)
                    if num_idx and not np.isnan(lo[num_idx]).all():
                        ax.fill_between(x[num_idx], lo[num_idx], hi_[num_idx], color=col, alpha=0.12, linewidth=0, zorder=1)
                if num_idx: ax.plot(x[num_idx], y[num_idx], "-o", color=col, lw=lw, ms=4.2, zorder=3)
                if oth_idx: ax.plot(x[oth_idx], y[oth_idx], "o", color=col, ms=4.2, zorder=3, mfc="white", mew=1.4)
                if k_ in ("pr_auc", "roc_auc"):
                    b = best_idx(list(y), True)
                    if b is not None:
                        ax.annotate(f"{y[b]:.4f}", (x[b], y[b]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.8,
                                    fontweight="bold", color="#111111", zorder=6)
            # giá trị được chọn
            if cl in labels:
                j = labels.index(cl); ax.axvline(x[j], color=C_STAR, ls="--", lw=1.1, zorder=2)
                for k_ in mets:
                    yv = df.at[ids[j], k_]
                    ax.plot([x[j]], [yv], marker="*", ms=11 if k_ in ("pr_auc", "roc_auc") else 8, color=C_STAR, mec="white", mew=0.6, zorder=5)
            elif cl is not None and _isnum(cl):
                xp = _xpos(labels, cl)
                if xp is not None:
                    ax.axvline(xp, color=C_STAR, ls="--", lw=1.1, zorder=2)
                    if r_ == 0:
                        ax.text(xp, 1.0, f" chọn {cl}\n (tìm ngẫu nhiên)", transform=ax.get_xaxis_transform(), color=C_STAR, fontsize=6.3,
                                va="top", ha="left")
            if allv:
                mn, mx = min(allv), max(allv); rg = max(mx - mn, 1e-3)
                ax.set_ylim(mn - 0.12 * rg, mx + 0.25 * rg)
            ax.set_xticks(x, [("★ " if l == cl else "") + _short(l) for l in labels], fontsize=6.6,
                          rotation=35 if len(labels) > 6 or max(len(l) for l in labels) > 5 else 0,
                          ha="right" if len(labels) > 6 or max(len(l) for l in labels) > 5 else "center")
            for t, l in zip(ax.get_xticklabels(), labels):
                if l == cl: t.set_color(C_STAR); t.set_fontweight("bold")
            ax.tick_params(axis="y", labelsize=6.5); ax.grid(alpha=.3, zorder=0)
            if r_ == 0:
                ctx = s.get("ctx", {}).get(p, "")
                ax.set_title(p + (f"\n(quét với {ctx})" if ctx else ""), fontsize=9 if not ctx else 8, fontweight="bold")
            if c == 0: ax.set_ylabel("PR-AUC · F1 · Recall@FPR1%" if r_ == 0 else "ROC-AUC", fontsize=7.5)
            if r_ == 1: ax.set_xlabel(f"giá trị {p}", fontsize=7)
    leg = [Line2D([], [], color=LINE_C["pr_auc"], lw=2.2, marker="o", ms=4, label="PR-AUC (chỉ số chọn) / ROC-AUC, dải nhạt = CI 95%"),
           Line2D([], [], color=LINE_C["f1_best_threshold"], lw=1.5, marker="o", ms=4, label="F1 (ngưỡng tối ưu)"),
           Line2D([], [], color=LINE_C["recall_at_fpr_1pct"], lw=1.5, marker="o", ms=4, label="Recall @ FPR 1%"),
           Line2D([], [], color=C_STAR, ls="--", marker="*", ms=9, label=f"giá trị trong cấu hình chọn {s['chosen']}")]
    fig.legend(handles=leg, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{f}: chỉ số thay đổi theo giá trị của {n} siêu tham số ảnh hưởng mạnh nhất", fontsize=10.5, fontweight="bold", y=1.055)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fn = os.path.join(outdir, f"L_{f}.png"); plt.savefig(fn, dpi=150, bbox_inches="tight"); plt.close()
    return fn, params
