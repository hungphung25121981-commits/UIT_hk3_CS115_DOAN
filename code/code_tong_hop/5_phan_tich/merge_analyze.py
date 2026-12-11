# Gộp kết quả cũ (283) + output các notebook Train đã xong -> chạy analyze.py
# [code_tong_hop] Bản gốc dùng đường dẫn tạm trên máy chủ Claude; nay nhận 2 tham số:
#   python merge_analyze.py <thư mục output Kaggle> <thư mục làm việc>
#   - <thư mục output Kaggle>: chứa train01 ... train14, mỗi thư mục có results.jsonl + preds.zip
#     (Output của 14 notebook Train trên Kaggle, tải về máy).
#   - <thư mục làm việc>: thư mục mới, kết quả gộp + đồ thị nằm ở <thư mục làm việc>/modeling/results/.
# Kết quả cũ, data và lr_baseline.json lấy từ <gốc dự án>/kaggle_upload/dataset/.
import json, os, glob, shutil, zipfile, subprocess, sys
from pathlib import Path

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
if len(sys.argv) < 3:
    sys.exit("Dùng: python merge_analyze.py <thư mục output Kaggle (train01..train14)> <thư mục làm việc>")
OUT_KAGGLE = os.path.abspath(sys.argv[1])
W = os.path.abspath(sys.argv[2])
if Path(W).resolve() == ROOT:
    sys.exit("Thư mục làm việc phải khác thư mục gốc dự án (script sẽ xoá và tạo lại <thư mục làm việc>/modeling/results).")
DS = str(ROOT / "kaggle_upload" / "dataset")
M = f"{W}/modeling"; R = f"{M}/results"; P = f"{R}/preds"
shutil.rmtree(R, ignore_errors=True); os.makedirs(P, exist_ok=True)
os.makedirs(f"{W}/data_clean", exist_ok=True); os.makedirs(f"{W}/reports", exist_ok=True)
for f in glob.glob(f"{DS}/*_clean.parquet"):
    d = f"{W}/data_clean/{os.path.basename(f)}"
    if not os.path.exists(d):
        try:
            os.symlink(f, d)
        except OSError:  # Windows thường không cho tạo symlink -> chép
            shutil.copy(f, d)
shutil.copy(f"{DS}/prior_results/lr_baseline.json", f"{W}/reports/lr_baseline.json")
rows = {}
srcs = [f"{DS}/prior_results/all_results.jsonl"] + sorted(glob.glob(f"{OUT_KAGGLE}/train*/results.jsonl"))
for f in srcs:
    for l in open(f, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["id"] not in rows or r.get("status") == "ok":
                rows[r["id"]] = r
with open(f"{R}/all_results.jsonl", "w", encoding="utf-8") as fo:
    for r in rows.values(): fo.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
for z in sorted(glob.glob(f"{DS}/prior_results/preds_prior_*.zip")) + sorted(glob.glob(f"{OUT_KAGGLE}/train*/preds.zip")):
    zipfile.ZipFile(z).extractall(P)
ok = sum(1 for r in rows.values() if r.get("status") == "ok")
print(f"{len(rows)} kết quả, OK {ok}, nguồn {len(srcs)} file; preds {len(os.listdir(P))}")
# analyze.py tìm data_clean/, reports/ và modeling/results/ dưới CS115_ROOT = thư mục làm việc
r = subprocess.run([sys.executable, str(HERE / "analyze.py")], cwd=str(HERE), capture_output=True, text=True,
                   env={**os.environ, "CS115_ROOT": W, "PYTHONIOENCODING": "utf-8"})
print(r.stdout[-2500:]); print(r.stderr[-2500:])
