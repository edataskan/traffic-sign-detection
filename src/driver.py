import fcntl, os, shutil, subprocess, sys, time, torch
lock = open("/content/driver.lock", "w")
try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: print("başka sürücü çalışıyor, çıkılıyor", flush=True); sys.exit(0)
OUT = "/content/drive/MyDrive/trafficsigndetection/outputs"
CF = [(640, "/content/tt100k_sub/data.yaml", "tt100k_640_b8_seed"),
      (1280, "/content/tt100k_sub/data.yaml", "tt100k_1280_b8_seed"),
      (640, "/content/tt100k_tiles/data.yaml", "tt100k_tile640_b8_seed")]
def load(p):
    for _ in range(3):
        try: return torch.load(p, map_location="cpu", weights_only=False)
        except Exception: time.sleep(5)
def state(n):
    b, l = f"{OUT}/{n}/weights/best.pt", f"{OUT}/{n}/weights/last.pt"
    if os.path.exists(b):
        ck = load(b)
        if ck is not None and ck.get("optimizer") is None: return "done"
    if os.path.exists(l):
        ck = load(l)
        if ck is not None and ck.get("optimizer") is not None and (ck.get("epoch") or 0) >= 1: return "resume"
    return "new"
for s in [0, 1, 2]:
    for imgsz, data, tag in CF:
        n = f"{tag}{s}"; st = state(n)
        if st == "done": continue
        if not os.path.exists(data): print("VERİ YOK:", data, flush=True); continue
        if st == "new" and os.path.isdir(f"{OUT}/{n}"):
            os.makedirs(f"{OUT}/old_runs", exist_ok=True)
            shutil.move(f"{OUT}/{n}", f"{OUT}/old_runs/{n}_stale_{int(time.time())}")
        print("==>", n, st, flush=True)
        if st == "resume": cmd = ["yolo", "detect", "train", "resume", f"model={OUT}/{n}/weights/last.pt"]
        else: cmd = ["yolo", "detect", "train", f"data={data}", "model=yolov8s.pt", f"imgsz={imgsz}", "epochs=100", f"seed={s}",
                     "batch=8", "cache=True", f"project={OUT}", f"name={n}", "exist_ok=True", "patience=30"]
        subprocess.run(cmd)
