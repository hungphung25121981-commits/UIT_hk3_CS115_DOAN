# ==== kernel_main.py : phần "main" của script chạy trên Kaggle ====
# Script trên Kaggle = core.py + dòng JOBS_JSON = ... + file này (orchestrator tự ghép).
# Ghi kết quả TỪNG job ngay khi xong (results.jsonl) để nếu kernel chết giữa chừng vẫn giữ được phần đã chạy.
import sys, platform, traceback

T_START = time.time()
SMOKE = os.environ.get("SMOKE") == "1"
BUDGET_S = float(os.environ.get("BUDGET_HOURS", "10.5")) * 3600  # Kaggle giới hạn 12h/phiên
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", "out")
os.makedirs(OUT_DIR, exist_ok=True)


def versions():
    v = {"python": platform.python_version(), "cpu_count": os.cpu_count()}
    for m in ["sklearn", "xgboost", "lightgbm", "catboost", "numpy", "pandas"]:
        try:
            v[m] = __import__(m).__version__
        except Exception as ex:
            v[m] = f"N/A ({ex})"
    return v


def main():
    jobs = json.loads(JOBS_JSON)
    shard = os.environ.get("SHARD_NAME", SHARD_NAME)
    env = versions(); print("ENV", env, flush=True)
    D = load_data()
    print(f"Data: train {D['Xtr'].shape}, valid {D['Xva'].shape}, test {D['Xte'].shape}", flush=True)
    res_path = os.path.join(OUT_DIR, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        done = {json.loads(l)["id"] for l in open(res_path) if l.strip()}
    for k, job in enumerate(jobs, 1):
        if job["id"] in done:
            continue
        elapsed = time.time() - T_START
        need = 60 * job.get("est_min", 5) * 2.5
        if elapsed + need > BUDGET_S:
            print(f"[skip-time] {job['id']} (đã chạy {elapsed/3600:.2f}h, cần ~{need/60:.0f} phút)", flush=True)
            continue
        print(f"[{k}/{len(jobs)}] {job['id']} {job['family']} {job['params']} (est {job.get('est_min')} min)", flush=True)
        with open(os.path.join(OUT_DIR, "current.txt"), "w") as f:  # để biết job nào làm sập kernel (nếu có)
            f.write(job["id"])
        try:
            r, preds = run_job(job, D, want_preds=not SMOKE)
            if preds is not None:
                # lưu phẳng (không thư mục con) để tải về dễ; cuối shard gom thành 1 file zip
                np.save(os.path.join(OUT_DIR, f"PRED_{job['id']}_valid.npy"), preds["valid"])
                np.save(os.path.join(OUT_DIR, f"PRED_{job['id']}_test.npy"), preds["test"].astype(np.float16))
            r["status"] = "ok"
        except Exception as ex:
            r = {"id": job["id"], "family": job["family"], "params": job["params"], "status": "error",
                 "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-2000:]}
        r.update({k2: job.get(k2) for k2 in ("tag", "also_tags", "xs", "sweep_param", "sweep_value", "variant", "est_min", "feature_set", "early_stop")})
        r["shard"] = shard; r["env"] = env
        with open(res_path, "a") as f:
            f.write(json.dumps(r, default=str) + "\n")
        print("   ->", r["status"], {k2: r.get(k2) for k2 in ("valid_roc_auc", "valid_pr_auc", "train_roc_auc",
                                                             "fit_seconds", "error")}, flush=True)
        gc.collect()
    if os.path.exists(os.path.join(OUT_DIR, "current.txt")):
        os.remove(os.path.join(OUT_DIR, "current.txt"))
    import zipfile, glob
    files = sorted(glob.glob(os.path.join(OUT_DIR, "PRED_*.npy")))
    if files:
        with zipfile.ZipFile(os.path.join(OUT_DIR, "preds.zip"), "a", zipfile.ZIP_STORED) as z:
            for fp in files:
                z.write(fp, os.path.basename(fp)); os.remove(fp)
    with open(os.path.join(OUT_DIR, "done.txt"), "w") as f:
        f.write(f"{shard} {(time.time()-T_START)/3600:.3f}h")
    print(f"XONG shard {shard} trong {(time.time()-T_START)/3600:.2f} giờ", flush=True)


if __name__ == "__main__":
    main()
