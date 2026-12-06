import csv, os, shutil, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
from tqdm import tqdm

BASE       = Path(os.environ.get("UGC_BASE", r"D:\UGC_Project"))   # set UGC_BASE to your project folder
VIDEO_DIR  = BASE / "renamed_videos"
FRAMES_DIR = BASE / "frames_full"
LOG_CSV    = FRAMES_DIR / "frames_log.csv"

TARGET_FPS = 5
MIN_SEC, MAX_SEC = 3.0, 15.0      # same rule for real and AI
MAX_SIDE    = 960                 # downscale long side (saves disk and time)
JPG_QUALITY = 92
NUM_WORKERS = 4                   # used only when run from Command Prompt
TEST_LIMIT  = None                  # test run on 10 videos; set to None for the full run
EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}

IN_JUPYTER = "ipykernel" in sys.modules   # parallel workers don't work in notebooks on Windows

def init_worker():
    cv2.setNumThreads(1)

def shrink(fr):
    h, w = fr.shape[:2]
    s = MAX_SIDE / max(h, w)
    return cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr

def extract(path_str):
    path = Path(path_str)
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return path.name, "unreadable", 0, 0.0, 0, 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1 or fps > 240:
            fps = 30.0
        step, max_read = fps / TARGET_FPS, int(MAX_SEC * fps)
        frames, i, nxt = [], 0, 0.0
        while i < max_read:                       # only the first 15 s is read
            ok, fr = cap.read()
            if not ok:
                break
            if i >= nxt - 1e-6:
                frames.append(shrink(fr)); nxt += step
            i += 1
        cap.release()
        dur = i / fps
        if dur < MIN_SEC or len(frames) < 4:
            return path.name, "too_short", len(frames), round(dur, 2), 0, 0
        out = FRAMES_DIR / path.stem
        if out.exists():
            shutil.rmtree(out)                    # redo a half-finished folder
        out.mkdir(parents=True)
        for k, fr in enumerate(frames):
            cv2.imwrite(str(out / f"frame_{k:04d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
        h, w = frames[0].shape[:2]
        return path.name, "ok", len(frames), round(min(dur, MAX_SEC), 2), w, h
    except Exception as e:
        return path.name, f"error: {e}", 0, 0.0, 0, 0

def main():
    import pandas as pd
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(BASE).free < 20e9:
        raise SystemExit("Less than 20 GB free on D:. Free some space first.")

    videos = sorted(p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in EXTS)
    done = set()
    if LOG_CSV.exists():
        for r in csv.DictReader(open(LOG_CSV, encoding="utf-8")):
            if r["status"] == "ok" and (FRAMES_DIR / Path(r["new_id"]).stem).exists():
                done.add(r["new_id"])
    todo = [p for p in videos if p.name not in done]

    args = [a for a in sys.argv[1:] if a.isdigit()]       # Command Prompt: python frame_extraction.py 10
    limit = int(args[0]) if args else TEST_LIMIT
    if limit:
        todo = todo[:limit]
        print(f"TEST RUN: limited to {limit} videos (set TEST_LIMIT = None for the full run)")

    workers = 1 if IN_JUPYTER else NUM_WORKERS
    print(f"Videos: {len(videos)} | already done: {len(done)} | to process: {len(todo)} | workers: {workers}")

    cols = ["new_id", "status", "n_frames", "duration_used_s", "width", "height"]
    is_new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if is_new:
            wr.writerow(cols)
        if workers <= 1:                                  # single process (Jupyter)
            for p in tqdm(todo):
                wr.writerow(extract(str(p))); f.flush()
        else:                                             # parallel (Command Prompt)
            with ProcessPoolExecutor(workers, initializer=init_worker) as ex:
                futs = [ex.submit(extract, str(p)) for p in todo]
                for fut in tqdm(as_completed(futs), total=len(futs)):
                    wr.writerow(fut.result()); f.flush()

    df = pd.read_csv(LOG_CSV).drop_duplicates("new_id", keep="last")
    df.to_csv(LOG_CSV, index=False)
    ok = df[df["status"] == "ok"]
    print("\nStatus counts:\n", df["status"].value_counts().to_string())
    print(f"\nTotal frames: {int(ok['n_frames'].sum())}")
    print("Frames per video (min/median/max):", ok["n_frames"].min(), ok["n_frames"].median(), ok["n_frames"].max())

if __name__ == "__main__":
    main()