"""
ĐIỀU PHỐI CHẠY TRÊN KAGGLE (chạy trên máy của bạn, tự động hoàn toàn).

  python orchestrator.py            # chạy đến khi xong hết (có thể tắt và chạy lại: tự tiếp tục)
  python orchestrator.py --status   # xem tiến độ
  python orchestrator.py --no-smoke # bỏ qua bước chạy thử

Quy trình:
  0. Đọc token 3 tài khoản (accounts.json), tự dò username.
  1. Upload dữ liệu đã xử lý (3 file parquet) thành dataset riêng tư trên MỖI tài khoản.
  2. Chạy thử (SMOKE): 1 kernel chạy TẤT CẢ cấu hình trên mẫu nhỏ + 15 cây -> bắt lỗi sớm (~15 phút).
  3. Chia các job thành shard (cân bằng theo thời gian ước lượng), đẩy lên 3 tài khoản.
     Kaggle tự xếp hàng; nếu bị từ chối do giới hạn phiên đồng thời thì lần sau tự đẩy lại.
  4. Theo dõi: kernel xong -> tải kết quả; job còn thiếu (hết giờ/sập) -> tự tạo kernel chạy lại.
  5. Xong hết -> gộp kết quả, chạy analyze.py (đồ thị + Excel + submission).
Trạng thái lưu ở runs/state.json, nên tắt máy rồi chạy lại vẫn tiếp tục đúng chỗ.
"""
import json, os, sys, time, subprocess, shutil, argparse, re, glob, zipfile, datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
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
# [code_tong_hop] Trạng thái, kết quả và accounts.json vẫn nằm ở <gốc dự án>/modeling/ như trước,
# để token Kaggle không bao giờ nằm trong thư mục code; analyze.py nay ở thư mục 5_phan_tich.
MODELING = ROOT / "modeling"
RES = MODELING / "results"
ACCOUNTS_F = MODELING / "accounts.json"
ANALYZE = HERE.parent / "5_phan_tich" / "analyze.py"
RUNS = MODELING / "runs"; RUNS.mkdir(parents=True, exist_ok=True)
STATE_F = RUNS / "state.json"
LOG_F = RUNS / "orchestrator.log"
DATA_DIR = ROOT / "data_clean"
DATASET_SLUG = "cs115-fraud-clean"
SHARDS_PER_ACC = 4         # 3 tài khoản x 4 = 12 kernel song song (Kaggle sẽ tự xếp hàng nếu vượt giới hạn)
POLL_S = 120               # chu kỳ kiểm tra
MAX_ATTEMPTS = 3           # mỗi job tối đa 3 lần (nếu kernel sập/hết giờ)
TARGET_SHARD_MIN = 4 * 60  # mỗi shard nhắm ~4 giờ ước lượng (giới hạn Kaggle 12 giờ, chừa dư)

sys.path.insert(0, str(HERE))
import grid  # noqa: E402


# ---------------------------------------------------------------- tiện ích
def log(*a):
    msg = f"[{datetime.datetime.now():%H:%M:%S}] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG_F, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def keep_awake():
    """Không cho Windows ngủ khi đang chạy (máy vẫn có thể tắt màn hình)."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def load_state():
    if STATE_F.exists():
        return json.loads(STATE_F.read_text(encoding="utf-8"))
    return {"accounts": {}, "kernels": {}, "jobs": {}, "smoke": None, "finished": False}


def save_state(S):
    tmp = STATE_F.with_suffix(".tmp")
    tmp.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, STATE_F)


def acc_env(acc):
    cfg = RUNS / "kcfg" / acc["name"]; cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "access_token").write_text(acc["token"], encoding="utf-8")
    env = dict(os.environ)
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        env.pop(k, None)
    env.update(KAGGLE_API_TOKEN=acc["token"], KAGGLE_CONFIG_DIR=str(cfg), PYTHONIOENCODING="utf-8",
               PYTHONUTF8="1")
    if acc.get("username"):
        env["KAGGLE_USERNAME"] = acc["username"]
    return env


KAGGLE_CLI = "import sys; sys.argv[0] = 'kaggle'; from kaggle.cli import main; main()"


def kaggle(acc, *args, timeout=900, check=False):
    cmd = [sys.executable, "-c", KAGGLE_CLI] + [str(a) for a in args]
    for attempt in range(4):
        try:
            p = subprocess.run(cmd, env=acc_env(acc), capture_output=True, timeout=timeout)
            out = (p.stdout or b"").decode("utf-8", "replace") + (p.stderr or b"").decode("utf-8", "replace")
            if p.returncode != 0 and re.search(r"429|Too Many|timed out|Connection|502|503|504", out) and attempt < 3:
                time.sleep(30 * (attempt + 1)); continue
            if check and p.returncode != 0:
                raise RuntimeError(f"kaggle {' '.join(map(str, args))} lỗi:\n{out}")
            return p.returncode, out
        except subprocess.TimeoutExpired:
            if attempt == 3:
                return 1, "timeout"
            time.sleep(20)
    return 1, "failed"


def detect_username(acc):
    code = ("import os\n"
            "from kaggle.api.kaggle_api_extended import KaggleApi\n"
            "a=KaggleApi(); a.authenticate()\n"
            "u=''\n"
            "for f in (lambda: a.config_values.get('username'), lambda: a.get_config_value('username'),"
            " lambda: a.config_values.get('user')):\n"
            "    try:\n        u = u or (f() or '')\n    except Exception: pass\n"
            "print('USERNAME=' + str(u))\n")
    try:
        p = subprocess.run([sys.executable, "-c", code], env=acc_env(acc), capture_output=True, timeout=120)
        m = re.search(r"USERNAME=(\S+)", p.stdout.decode("utf-8", "replace"))
        if m and m.group(1) not in ("None", ""):
            return m.group(1)
        log("   (cách 1 không ra username)", (p.stdout + p.stderr).decode("utf-8", "replace")[-300:])
    except Exception as ex:
        log("   (lỗi dò username)", ex)
    # cách 2: kaggle config view
    rc, out = kaggle(acc, "config", "view", timeout=120)
    m = re.search(r"username:\s*(\S+)", out)
    if m and m.group(1).lower() not in ("none", "null"):
        return m.group(1)
    # cách 3: tạo 1 kernel nháp? -> không; thử liệt kê kernel/dataset của chính mình
    for what in (["kernels", "list", "--mine", "--csv", "--page-size", "5"], ["datasets", "list", "--mine", "--csv"]):
        rc, out = kaggle(acc, *what, timeout=120)
        m = re.search(r"^([A-Za-z0-9_\-]+)/[A-Za-z0-9_\-]+,", out, re.M)
        if m:
            return m.group(1)
    log("   (không tự dò được username)", out[-300:])
    return None


# ---------------------------------------------------------------- bước 0: tài khoản
def setup_accounts(S):
    cfg = json.loads(ACCOUNTS_F.read_text(encoding="utf-8"))
    for a in cfg["accounts"]:
        name = a["name"]
        st = S["accounts"].setdefault(name, {"name": name})
        st["token"] = a["token"]
        if a.get("username"):
            st["username"] = a["username"]
        if not st.get("username"):
            log(f"Dò username cho {name} ...")
            u = detect_username(st)
            while not u:
                u = input(f">>> Nhập username Kaggle của {name} (token ...{a['token'][-6:]}): ").strip()
            st["username"] = u
        log(f"{name}: username = {st['username']}")
    save_state(S)
    return [S["accounts"][a["name"]] for a in cfg["accounts"]]


# ---------------------------------------------------------------- bước 1: dataset
def ensure_dataset(S, acc):
    ref = f"{acc['username']}/{DATASET_SLUG}"
    if acc.get("dataset_ready"):
        return True
    rc, out = kaggle(acc, "datasets", "status", ref, timeout=120)
    if rc == 0 and "ready" in out.lower():
        acc["dataset_ready"] = True; save_state(S); log(f"{acc['name']}: dataset {ref} đã sẵn sàng"); return True
    if not acc.get("dataset_created"):
        d = RUNS / "dataset_upload"; d.mkdir(exist_ok=True)
        for fn in ("train_clean.parquet", "valid_clean.parquet", "test_clean.parquet", "encoders.json"):
            if not (d / fn).exists():
                shutil.copy2(DATA_DIR / fn, d / fn)
        meta = {"title": DATASET_SLUG, "id": ref, "licenses": [{"name": "CC0-1.0"}]}
        (d / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        log(f"{acc['name']}: upload dataset {ref} (~45MB) ...")
        rc, out = kaggle(acc, "datasets", "create", "-p", d, timeout=3600)
        log("   ", out.strip()[-300:])
        if rc == 0 or "already" in out.lower() or "exists" in out.lower():
            acc["dataset_created"] = True; save_state(S)
        else:
            return False
    return False  # đợi đến khi status = ready


# ---------------------------------------------------------------- shard
def split_shards(jobs, n_shards):
    """Chia cân bằng theo thời gian ước lượng (Longest Processing Time first)."""
    bins = [[0.0, []] for _ in range(n_shards)]
    for j in sorted(jobs, key=lambda j: -j["est_min"]):
        b = min(bins, key=lambda b: b[0]); b[0] += j["est_min"]; b[1].append(j)
    out = []
    for tot, js in bins:
        if js:
            out.append(sorted(js, key=lambda j: j["est_min"]))  # job nhanh trước -> nếu hết giờ vẫn được nhiều job
    return out


def make_script(jobs, shard_name, smoke=False):
    core = (HERE / "core.py").read_text(encoding="utf-8")
    main = (HERE / "kernel_main.py").read_text(encoding="utf-8")
    head = "# AUTO-GENERATED by orchestrator.py — CS115 Trees/Forests/Bagging/Boosting\n"
    if smoke:
        head += "import os\nos.environ['SMOKE'] = '1'\n"
    return (head + core + "\n\n" + f"SHARD_NAME = {shard_name!r}\n" +
            f"JOBS_JSON = {json.dumps(json.dumps(jobs, ensure_ascii=False))}\n\n" + main)


def push_kernel(S, acc, slug, jobs, smoke=False):
    d = RUNS / "kernels" / slug; d.mkdir(parents=True, exist_ok=True)
    (d / "script.py").write_text(make_script(jobs, slug, smoke), encoding="utf-8")
    meta = {"id": f"{acc['username']}/{slug}", "title": slug, "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [f"{acc['username']}/{DATASET_SLUG}"],
            "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    rc, out = kaggle(acc, "kernels", "push", "-p", d, timeout=600)
    ok = rc == 0 and not re.search(r"error|maximum|limit|exceed|invalid", out, re.I)
    log(f"{acc['name']}: push {slug} ({len(jobs)} job, ~{sum(j['est_min'] for j in jobs)/60:.1f}h) ->",
        "OK" if ok else "CHƯA ĐƯỢC", out.strip()[-250:])
    return ok


def kernel_status(acc, ref):
    rc, out = kaggle(acc, "kernels", "status", ref, timeout=120)
    if rc != 0:
        return "unknown", out
    m = re.search(r'status\s+"?([A-Za-z_\.]+)"?', out)
    s = (m.group(1) if m else out.strip()[-60:]).lower()
    s = s.replace("kernelworkerstatus.", "").replace("_", "")
    return s, out


def download_output(acc, ref, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rc, out = kaggle(acc, "kernels", "output", ref, "-p", dest, timeout=3600)
    return rc == 0, out


def read_results(dest):
    res = []
    f = dest / "results.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    res.append(json.loads(line))
                except Exception:
                    pass
    return res


# ---------------------------------------------------------------- vòng lặp chính
def all_jobs():
    return {j["id"]: j for j in grid.build_grid()}


def run(args):
    keep_awake()
    S = load_state()
    accs = setup_accounts(S)
    JOBS = all_jobs()
    log(f"Lưới: {len(JOBS)} cấu hình, ~{sum(j['est_min'] for j in JOBS.values())/60:.1f} giờ CPU ước lượng")
    for jid in JOBS:
        S["jobs"].setdefault(jid, {"status": "pending", "attempts": 0})

    # 1. dataset trên mọi tài khoản
    while True:
        ready = [ensure_dataset(S, a) for a in accs]
        if all(ready):
            break
        log("Đợi dataset xử lý xong trên Kaggle ..."); time.sleep(45)

    # 2. smoke test
    if not args.no_smoke and S.get("smoke") != "passed":
        smoke_test(S, accs[0], JOBS)

    # 3+4. phân phối & theo dõi
    while True:
        progress = schedule_and_poll(S, accs, JOBS)
        save_state(S)
        if progress == "done":
            break
        time.sleep(POLL_S)

    log("TẤT CẢ ĐÃ XONG. Gộp kết quả và phân tích ...")
    merge_results(S, JOBS)
    S["finished"] = True; save_state(S)
    subprocess.run([sys.executable, str(ANALYZE)], cwd=str(ANALYZE.parent))
    log("HOÀN TẤT. Xem thư mục modeling/results/")


def smoke_test(S, acc, JOBS):
    slug = "cs115-trees-smoke"
    ref = f"{acc['username']}/{slug}"
    if S.get("smoke") is None:
        jobs = list(JOBS.values())
        while not push_kernel(S, acc, slug, jobs, smoke=True):
            time.sleep(60)
        S["smoke"] = "running"; save_state(S)
    log("Đang chạy thử (SMOKE) trên mẫu nhỏ để bắt lỗi trước (~15-40 phút) ...")
    t0 = time.time(); last = None
    while True:
        st, raw = kernel_status(acc, ref)
        if st != last:
            log(f"   smoke: {st}"); last = st
        if st in ("complete", "error", "cancelacknowledged", "cancelrequested") or time.time() - t0 > 4 * 3600:
            break
        time.sleep(60)
    dest = RUNS / "outputs" / slug
    download_output(acc, ref, dest)
    res = read_results(dest)
    ok = [r for r in res if r.get("status") == "ok"]; err = [r for r in res if r.get("status") != "ok"]
    log(f"SMOKE: kernel={st}, {len(ok)} OK, {len(err)} lỗi / {len(JOBS)} cấu hình")
    errs = {}
    for r in err:
        errs.setdefault(r.get("error", "?")[:160], []).append(r["id"])
    for e, ids in errs.items():
        log(f"   LỖI ({len(ids)}): {e}  -> {ids[:6]}")
    (RUNS / "smoke_errors.json").write_text(json.dumps(errs, ensure_ascii=False, indent=1), encoding="utf-8")
    if len(ok) < 0.5 * len(JOBS):
        log("!!! Chạy thử thất bại quá nhiều. Dừng lại để không phí giờ Kaggle.")
        log("!!! Gửi file modeling/runs/orchestrator.log và runs/outputs/cs115-trees-smoke/*.log cho Claude để sửa.")
        S["smoke"] = None; save_state(S)
        sys.exit(2)
    for ids in errs.values():  # cấu hình lỗi chắc chắn -> không chạy thật (đánh dấu lỗi)
        for i in ids:
            S["jobs"][i] = {"status": "error", "attempts": 0, "error": "lỗi khi chạy thử: " + next(
                e for e, v in errs.items() if i in v)}
    S["smoke"] = "passed"; save_state(S)


def schedule_and_poll(S, accs, JOBS):
    by_name = {a["name"]: a for a in accs}
    # --- cập nhật trạng thái kernel đang chạy
    for slug, k in S["kernels"].items():
        if k["state"] not in ("pushed",):
            continue
        acc = by_name[k["account"]]
        ref = f"{acc['username']}/{slug}"
        st, raw = kernel_status(acc, ref)
        if st != k.get("last_status"):
            log(f"{slug}: {st}"); k["last_status"] = st
        if st == "running" and not k.get("running_at"):
            k["running_at"] = time.time()
        now = time.time()  # quá 13h kể từ lúc chạy (Kaggle giới hạn 12h) hoặc 30h kể từ lúc đẩy -> coi như kết thúc
        stuck = (now - k.get("running_at", now) > 13 * 3600) or (now - k.get("pushed_at", now) > 30 * 3600)
        if st in ("complete", "error", "cancelacknowledged") or stuck:
            dest = RUNS / "outputs" / slug
            ok, out = download_output(acc, ref, dest)
            if not ok:
                log(f"{slug}: tải output lỗi, thử lại sau. {out[-200:]}"); continue
            res = {r["id"]: r for r in read_results(dest)}
            crashed = (dest / "current.txt").read_text().strip() if (dest / "current.txt").exists() else None
            for jid in k["jobs"]:
                J = S["jobs"][jid]
                if jid in res:
                    J["status"] = res[jid]["status"]; J["kernel"] = slug
                else:
                    J["attempts"] += 1
                    J["status"] = "failed" if J["attempts"] >= MAX_ATTEMPTS else "pending"
                    if jid == crashed:
                        J["crash"] = J.get("crash", 0) + 1
                        if J["crash"] >= 2:
                            J["status"] = "failed"
            k["state"] = "finished"
            n_ok = sum(1 for r in res.values() if r["status"] == "ok")
            log(f"{slug}: XONG ({st}) — {n_ok}/{len(k['jobs'])} job OK" + (f", sập ở {crashed}" if crashed else ""))

    # --- đẩy job còn chờ
    in_flight = {j for k in S["kernels"].values() if k["state"] in ("pushed", "queued_local") for j in k["jobs"]}
    pending = [JOBS[j] for j, v in S["jobs"].items() if v["status"] == "pending" and j not in in_flight and j in JOBS]
    if pending:
        tot = sum(j["est_min"] for j in pending)
        n_shards = max(1, min(len(accs) * SHARDS_PER_ACC, round(tot / TARGET_SHARD_MIN + 0.49)))
        n_shards = max(n_shards, min(len(accs) * SHARDS_PER_ACC, len(pending) // 3 or 1))
        for jobs in split_shards(pending, n_shards):
            # tài khoản ít kernel đang chạy nhất
            load = {a["name"]: sum(1 for k in S["kernels"].values() if k["account"] == a["name"]
                                   and k["state"] in ("pushed", "queued_local")) for a in accs}
            acc = by_name[min(load, key=load.get)]
            S["round"] = S.get("round", 0) + 1
            slug = f"cs115-trees-{acc['name']}-{S['round']:02d}"
            S["kernels"][slug] = {"account": acc["name"], "jobs": [j["id"] for j in jobs], "state": "queued_local"}
    # thử đẩy kernel chưa đẩy được
    for slug, k in S["kernels"].items():
        if k["state"] == "queued_local":
            acc = by_name[k["account"]]
            running = sum(1 for kk in S["kernels"].values() if kk["account"] == acc["name"] and kk["state"] == "pushed")
            if running >= SHARDS_PER_ACC:
                continue
            if push_kernel(S, acc, slug, [JOBS[j] for j in k["jobs"]]):
                k["state"] = "pushed"; k["pushed_at"] = time.time()
            save_state(S)

    # --- tiến độ
    cnt = {}
    for v in S["jobs"].values():
        cnt[v["status"]] = cnt.get(v["status"], 0) + 1
    active = [s for s, k in S["kernels"].items() if k["state"] in ("pushed", "queued_local")]
    log(f"Tiến độ: {cnt} | kernel đang chạy/chờ: {len(active)}")
    if not active and not any(v["status"] == "pending" for v in S["jobs"].values()):
        return "done"
    return "running"


def merge_results(S, JOBS):
    allres, seen = [], set()
    out_root = RUNS / "outputs"
    pred_dir = RES / "preds"; pred_dir.mkdir(parents=True, exist_ok=True)
    for d in sorted(out_root.glob("cs115-trees-*")):
        if d.name.endswith("smoke"):
            continue
        for r in read_results(d):
            if r["id"] in seen and r.get("status") != "ok":
                continue
            if r["id"] in seen:
                allres = [x for x in allres if x["id"] != r["id"]]
            seen.add(r["id"]); allres.append(r)
        z = d / "preds.zip"
        if z.exists():
            with zipfile.ZipFile(z) as zz:
                zz.extractall(pred_dir)
        for f in d.glob("PRED_*.npy"):
            shutil.copy2(f, pred_dir / f.name)
    for jid, v in S["jobs"].items():
        if jid not in seen and jid in JOBS:
            j = JOBS[jid]
            allres.append({"id": jid, "family": j["family"], "params": j["params"], "status": v["status"],
                           "error": v.get("error", "không hoàn thành"), **{k: j.get(k) for k in (
                               "tag", "also_tags", "xs", "sweep_param", "sweep_value", "variant", "est_min",
                               "feature_set", "early_stop")}})
    p = RES; p.mkdir(parents=True, exist_ok=True)
    with open(p / "all_results.jsonl", "w", encoding="utf-8") as f:
        for r in allres:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    log(f"Đã gộp {len(allres)} kết quả -> results/all_results.jsonl")


def show_status():
    S = load_state()
    cnt = {}
    for v in S["jobs"].values():
        cnt[v["status"]] = cnt.get(v["status"], 0) + 1
    print("Jobs:", cnt)
    for s, k in S["kernels"].items():
        print(f"  {s:32s} {k['account']:5s} {k['state']:13s} {k.get('last_status',''):12s} {len(k['jobs'])} job")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--merge-only", action="store_true", help="chỉ gộp kết quả đã tải + phân tích")
    args = ap.parse_args()
    if args.status:
        show_status()
    elif args.merge_only:
        S = load_state(); merge_results(S, all_jobs())
        subprocess.run([sys.executable, str(ANALYZE)], cwd=str(ANALYZE.parent))
    else:
        run(args)
