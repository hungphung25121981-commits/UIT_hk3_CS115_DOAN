import json, re, os, sys
# [code_tong_hop] Bản gốc đọc từ đường dẫn của máy chủ Claude; nay đọc 4 notebook đợt 1 ngay cạnh file này.
# Dùng: python build_notebooks.py <thư mục ra>   (sinh lại train01..train14 + manifest.json)
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dot1_notebooks")
if len(sys.argv) < 2:
    sys.exit("Dùng: python build_notebooks.py <thư mục ra>")
OUT = sys.argv[1]
ACCS = ["creeperthnh", "helloworld2kk7", "hihihaha2kk"]
SUMMARY_SLUG = "cs115-summary-401-models-tables-charts"

def slug(t):
    return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")

# lấy core + kernel_main từ notebook cũ, gom toàn bộ 118 job
jobs = []
for i in (1, 2, 3):
    s = "".join(json.load(open(f"{SRC}/cs115-trees-con-lai-{i}.ipynb"))["cells"][1]["source"])
    lines = s.split("\n")
    js = [l for l in lines if l.startswith("JOBS_JSON = ")][0]
    jobs += json.loads(eval(js[len("JOBS_JSON = "):]))
    if i == 1:
        k_shard = [n for n, l in enumerate(lines) if l.startswith("SHARD_NAME = ")][0]
        k_main = [n for n, l in enumerate(lines) if l.startswith("# ==== kernel_main.py")][0]
        core = "\n".join(lines[1:k_shard]).rstrip() + "\n"
        main_code = "\n".join(lines[k_main:]).rstrip() + "\n"
assert len(jobs) == 118 and len({j["id"] for j in jobs}) == 118

# nhóm theo họ model -> số phần
GROUPS = [
    ("RandomForest", ["RandomForest"], 3, "Random Forest (bagging + chọn ngẫu nhiên đặc trưng ở mỗi nút)"),
    ("ExtraTrees", ["ExtraTrees"], 1, "Extra Trees (ngưỡng chia ngẫu nhiên)"),
    ("Bagging", ["Bagging"], 2, "Bagging với Decision Tree làm mô hình cơ sở"),
    ("AdaBoost", ["AdaBoost"], 2, "AdaBoost (boosting đánh lại trọng số mẫu, cây nông làm cơ sở)"),
    ("GradientBoosting", ["GradientBoosting"], 2, "Gradient Boosting của sklearn (boosting theo gradient, bản kinh điển)"),
    ("CatBoost + HistGB", ["CatBoost", "HistGradientBoosting"], 1, "CatBoost và HistGradientBoosting (boosting theo histogram)"),
    ("XGBoost + XGB-RF", ["XGBoost", "XGBoost-RF"], 2, "XGBoost và XGBoost chế độ Random Forest"),
    ("LightGBM + LGBM-RF", ["LightGBM", "LightGBM-RF"], 1, "LightGBM và LightGBM chế độ Random Forest"),
]
parts = []
for label, fams, n, desc in GROUPS:
    js = sorted([j for j in jobs if j["family"] in fams], key=lambda j: -j["est_min"])
    bins = [[] for _ in range(n)]
    for j in js:  # LPT: job dài nhất vào phần đang nhẹ nhất
        min(bins, key=lambda b: sum(x["est_min"] for x in b)).append(j)
    for p, b in enumerate(bins, 1):
        b.sort(key=lambda j: (j["family"], j["est_min"]))
        parts.append(dict(label=label + (f" {p}/{n}" if n > 1 else ""), desc=desc, jobs=b))
assert sum(len(p["jobs"]) for p in parts) == 118
N = len(parts)

# chia acc: phần nặng trước, vào acc đang nhẹ nhất
load = {a: 0.0 for a in ACCS}
for p in sorted(parts, key=lambda p: -sum(j["est_min"] for j in p["jobs"])):
    a = min(ACCS, key=lambda a: (load[a], ACCS.index(a)))
    p["acc"] = a; load[a] += sum(j["est_min"] for j in p["jobs"])

def md_cell(t): return {"cell_type": "markdown", "metadata": {}, "source": t}
def code_cell(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}

def fmt_params(pr):
    return ", ".join(f"{k}={v}" for k, v in pr.items())

manifest = []
for k, p in enumerate(parts, 1):
    n = len(p["jobs"]); est_h = sum(j["est_min"] for j in p["jobs"]) / 60
    title = f"CS115 Train {k:02d} {p['label']} - {n} configs"
    assert len(title) <= 50, title
    sl = slug(title); acc = p["acc"]
    fams = sorted({j["family"] for j in p["jobs"]})
    rows = "\n".join(
        f"| {i} | `{j['id']}` | {j['family']} | {j.get('sweep_param') or j.get('variant') or ''} | {'' if j.get('sweep_value') is None else j.get('sweep_value')} | {fmt_params(j['params'])} | {j['est_min']:.0f} |"
        for i, j in enumerate(p["jobs"], 1))
    header = f"""# CS115 · Train {k:02d}/{N} · {p['label']}

**Đồ án CS115: Trees, Forests, Bagging, Boosting (phát hiện giao dịch thẻ gian lận).**

| | |
|---|---|
| Họ mô hình | {', '.join(fams)}: {p['desc']} |
| Số cấu hình chạy ở notebook này | **{n}** |
| Thời gian ước tính | khoảng {est_h:.1f} giờ CPU (Kaggle, 4 nhân) |
| Dữ liệu | dataset `{acc}/cs115-fraud-clean`: train/valid/test đã xử lý, 48 biến, nhãn `is_fraud` |
| Đánh giá | trên tập valid (80/20, stratify, seed 42): ROC-AUC, PR-AUC, F1, precision, recall, MCC, log loss, thời gian train |
| Tài khoản Kaggle | `{acc}` |

**Bối cảnh:** lưới siêu tham số có tổng cộng 401 cấu hình. 283 cấu hình đã chạy xong trước đó (kết quả nằm trong dataset, thư mục `prior_results`). 118 cấu hình còn lại được chia theo họ mô hình thành {N} notebook `CS115 Train 01` đến `CS115 Train {N:02d}`, chạy song song trên 3 tài khoản. Notebook này là phần {k:02d}.

**Output:** `results.jsonl` (mỗi dòng là 1 cấu hình: siêu tham số + toàn bộ chỉ số) và `preds.zip` (xác suất dự đoán trên valid/test, dùng để vẽ ROC/PR và ensemble). Bảng kết quả hiện ở ô cuối notebook. Notebook **CS115 Summary** gộp kết quả của cả {N} notebook với 283 kết quả cũ rồi vẽ toàn bộ đồ thị.

### Các cấu hình chạy ở notebook này

| # | ID | Họ | Tham số đang quét | Giá trị | Toàn bộ siêu tham số | Ước tính (phút) |
|---|---|---|---|---|---|---|
{rows}
"""
    jobs_txt = "[\n" + ",\n".join(json.dumps(j, ensure_ascii=False) for j in p["jobs"]) + "\n]"
    assert "'''" not in jobs_txt
    cells = [
        md_cell(header),
        md_cell("## 1. Code dùng chung\nĐọc dữ liệu, dựng mô hình từ (họ, siêu tham số), tính chỉ số đánh giá (kèm khoảng tin cậy bootstrap) và đường cong theo số cây."),
        code_cell(core),
        md_cell(f"## 2. Danh sách {n} cấu hình của notebook này\nMỗi dòng là 1 cấu hình: `id`, họ mô hình, tham số đang quét và toàn bộ siêu tham số."),
        code_cell(f"SHARD_NAME = {sl!r}\nJOBS_JSON = r'''{jobs_txt}'''\nprint(len(json.loads(JOBS_JSON)), 'cấu hình')\n"),
        md_cell("## 3. Chạy lần lượt từng cấu hình\nKết quả của mỗi cấu hình được ghi ngay vào `results.jsonl` khi xong, nên nếu notebook dừng giữa chừng thì phần đã chạy vẫn còn."),
        code_cell(main_code),
        md_cell("## 4. Bảng kết quả\nSắp xếp theo ROC-AUC trên valid (cao xuống thấp)."),
        code_cell("""import pandas as pd, json
rows = [json.loads(l) for l in open('/kaggle/working/results.jsonl') if l.strip()]
df = pd.DataFrame(rows)
cols = ['id', 'family', 'sweep_param', 'sweep_value', 'status', 'valid_roc_auc', 'valid_pr_auc', 'valid_best_f1',
        'valid_precision_best', 'valid_recall_best', 'valid_mcc_best', 'train_roc_auc', 'fit_seconds', 'params', 'error']
df = df[[c for c in cols if c in df.columns]]
if 'valid_roc_auc' in df.columns:
    df = df.sort_values('valid_roc_auc', ascending=False)
pd.set_option('display.max_colwidth', 120); pd.set_option('display.width', 250)
print(f"{(df['status'] == 'ok').sum()} / {len(df)} cấu hình chạy OK")
df.round(4)
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = os.path.join(OUT, f"train{k:02d}"); os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, f"{sl}.ipynb"), "w"), ensure_ascii=False, indent=1)
    meta = {"id": f"{acc}/{sl}", "title": title, "code_file": f"{sl}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [f"{acc}/cs115-fraud-clean"], "competition_sources": [], "kernel_sources": [],
            "keywords": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), ensure_ascii=False, indent=1)
    manifest.append(dict(k=k, title=title, slug=sl, acc=acc, n=n, est_h=round(est_h, 2), ids=[j["id"] for j in p["jobs"]], dir=d))
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
for m in manifest:
    print(f"{m['k']:02d} {m['acc']:15s} n={m['n']:2d} {m['est_h']:4.1f}h  {m['title']}")
print({a: round(v / 60, 1) for a, v in load.items()})
