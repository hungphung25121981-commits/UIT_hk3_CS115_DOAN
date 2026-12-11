# ==== run_local.py : chạy lưới mô hình trên 1 máy (không cần Kaggle) ====
# Dùng chung core.py + grid.py với bản Kaggle. Kết quả ghi nối tiếp vào results/all_results.jsonl
# (chạy lại sẽ bỏ qua cấu hình đã xong), dự đoán lưu ở results/preds/.
#   python run_local.py                 # chạy tất cả cấu hình trong grid.py
#   python run_local.py --max-est 6     # bỏ cấu hình ước lượng > 6 phút
#   python run_local.py --ids DT_001,RF_001
import argparse, json, os, sys, time, traceback, platform
from pathlib import Path
import numpy as np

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
from grid import build_grid

# [code_tong_hop] Kết quả vẫn ghi vào chỗ cũ: <gốc dự án>/modeling/results (không để lẫn vào thư mục code)
RES = ROOT / "modeling" / "results"; PRED = RES / "preds"
RES.mkdir(parents=True, exist_ok=True); PRED.mkdir(exist_ok=True)
OUT = RES / "all_results.jsonl"


def versions():
    v = {"python": platform.python_version(), "cpu_count": os.cpu_count(), "machine": "local"}
    for m in ["sklearn", "xgboost", "lightgbm", "catboost", "numpy", "pandas"]:
        try:
            v[m] = __import__(m).__version__
        except Exception as ex:
            v[m] = f"N/A ({ex})"
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--families", default="")
    ap.add_argument("--max-est", type=float, default=1e9)
    ap.add_argument("--order", default="cheap", choices=["cheap", "grid"])
    ap.add_argument("--deadline", type=float, default=0, help="unix time: không bắt đầu job mới sau mốc này")
    ap.add_argument("--workers", type=int, default=1, help="số tiến trình song song")
    ap.add_argument("--threads", type=int, default=1, help="số luồng cho mỗi mô hình khi chạy song song")
    a = ap.parse_args()
    jobs = build_grid()
    if a.ids:
        ids = set(a.ids.split(",")); jobs = [j for j in jobs if j["id"] in ids]
    if a.families:
        fs = set(a.families.split(",")); jobs = [j for j in jobs if j["family"] in fs]
    jobs = [j for j in jobs if j["est_min"] <= a.max_est]
    if a.order == "cheap":  # cấu hình gốc của mỗi họ chạy trước, sau đó từ rẻ đến đắt
        jobs.sort(key=lambda j: (not j["tag"].endswith(":base"), j["est_min"]))
    done = set()
    if OUT.exists():
        done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines()
                if l.strip() and json.loads(l).get("status") == "ok"}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{len(todo)} cấu hình cần chạy ({len(done)} đã xong)", flush=True)
    global DEADLINE
    DEADLINE = a.deadline
    env = versions(); env["workers"] = a.workers
    if a.workers > 1:
        import multiprocessing as mp
        env["threads_per_model"] = a.threads
        with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.threads,), maxtasksperchild=8) as pool:
            for k, r in enumerate(pool.imap_unordered(_work, todo), 1):
                _record(r, env, k, len(todo))
    else:
        _init(core.NTHREADS)
        for k, job in enumerate(todo, 1):
            _record(_work(job), env, k, len(todo))


DEADLINE = 0
_D = None


def _init(nthreads):
    global _D
    core.NTHREADS = nthreads
    _D = core.load_data()


def _work(job):
    if DEADLINE and time.time() > DEADLINE:
        return {"id": job["id"], "family": job["family"], "params": job["params"], "status": "skipped",
                "error": "không chạy: hết thời gian cho phép", "_job": job}
    try:
        r, preds = core.run_job(job, _D, want_preds=True)
        np.save(PRED / f"PRED_{job['id']}_valid.npy", preds["valid"])
        np.save(PRED / f"PRED_{job['id']}_test.npy", preds["test"].astype(np.float16))
        r["status"] = "ok"
    except Exception as ex:
        r = {"id": job["id"], "family": job["family"], "params": job["params"], "status": "error",
             "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-2000:]}
    r["_job"] = job
    return r


def _record(r, env, k, n):
    job = r.pop("_job")
    r.update({k2: job.get(k2) for k2 in ("tag", "also_tags", "xs", "sweep_param", "sweep_value", "variant",
                                         "est_min", "feature_set", "early_stop")})
    r["shard"] = "local"; r["env"] = env
    if r["status"] != "skipped":
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"[{k}/{n}] {r['id']} ->", r["status"], {x: r.get(x) for x in ("valid_roc_auc", "valid_pr_auc", "fit_seconds", "error")},
          flush=True)

if __name__ == "__main__":
    main()
