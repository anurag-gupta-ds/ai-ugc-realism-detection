"""
extra_features_w25.py

Adds 6 features that (1) split "motion" into camera motion, person-area motion and background shimmer,
and (2) look for face artifacts. It reuses the saved 25-frame windows and landmarks,
so MediaPipe is NOT run again (much faster than the first extraction).

Run from Command Prompt:
    python extra_features_w25.py 10     (test on 10 videos)
    python extra_features_w25.py        (all videos; safe to stop and restart)
"""
import csv, os, sys, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2
from tqdm import tqdm

BASE         = Path(os.environ.get("UGC_BASE", r"D:\UGC_Project"))   # set UGC_BASE to your project folder
FRAMES_DIR   = BASE / "frames_full"
LM_DIR       = BASE / "features_full" / "landmarks_w25"
FEATURES_W25 = BASE / "features_full" / "features_w25.csv"
MANIFEST     = BASE / "renamed_private" / "manifest.csv"
OUT_CSV      = BASE / "features_full" / "features_extra_w25.csv"

TARGET_FPS      = 5
N_FRAMES        = 25            # same equal window as features_w25.csv
NUM_WORKERS     = 4             # use 2 if the PC lags
TEST_LIMIT      = None          # or a number, for a test run inside Jupyter
VIS_THRESH      = 0.5           # pose joints below this visibility are ignored
MIN_BG_FRACTION = 0.15          # background features need at least 15% of the frame outside the person box
IN_JUPYTER      = "ipykernel" in sys.modules

NEW_FEATURES = [
    "flow_camera",              # global frame shift per second (pans, handheld shake)
    "flow_person_resid",        # motion left inside the person box after removing camera motion
    "flow_bg_resid",            # motion left in the background after removing camera motion (shimmer / warping)
    "face_nonrigid_motion",     # change of face shape after removing face position and size
    "face_brightness_flicker",  # brightness variation over time inside the face box
    "bg_brightness_flicker",    # brightness variation over time in the background
]


def sample_times(n, fps):
    """Rebuilds the real time (seconds) of each sampled frame, the same way frame_extraction.py picked them."""
    step, nxt, i, idx = fps / TARGET_FPS, 0.0, 0, []
    while len(idx) < n:
        if i >= nxt - 1e-6:
            idx.append(i); nxt += step
        i += 1
    return np.array(idx) / fps


def nmean(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def cv(x):
    """Coefficient of variation (std / mean) of a brightness series."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.std() / x.mean()) if x.size >= 5 and x.mean() > 1 else np.nan


def person_box(face_t, pose_t):
    """Box (x0, y0, x1, y1 in 0-1 coordinates) around the person in one frame, or None."""
    pts = []
    if pose_t is not None:
        ok = np.isfinite(pose_t[:, 0]) & (pose_t[:, 3] >= VIS_THRESH)
        if ok.sum() >= 3:
            pts.append(pose_t[ok][:, :2])
    face_ok = face_t is not None and np.isfinite(face_t[0, 0])
    if face_ok and not pts:                              # only a face: grow the box down over the body
        p = face_t[:, :2]
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        w, h = x1 - x0, y1 - y0
        x0, x1, y0, y1 = x0 - w, x1 + w, y0 - 0.5 * h, y1 + 3 * h
    elif pts:
        p = np.vstack(pts + ([face_t[:, :2]] if face_ok else []))
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        w, h = x1 - x0, y1 - y0
        x0, x1, y0, y1 = x0 - 0.1 * w, x1 + 0.1 * w, y0 - 0.1 * h, y1 + 0.1 * h
    else:
        return None
    return max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)


def box_mask(box, h, w):
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = box
    m[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = True
    return m


def compute_extra(grays, face, pose, W, H, t):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n = len(grays)
        dt = np.diff(t)
        boxes = [person_box(face[k], pose[k]) for k in range(n)]
        face_boxes = [(face[k][:, :2].min(0).tolist() + face[k][:, :2].max(0).tolist())
                      if np.isfinite(face[k][0, 0]) else None for k in range(n)]

        cam_l, per_l, bg_l = [], [], []
        for k in range(n - 1):
            a, b = grays[k], grays[k + 1]
            h, w = a.shape
            flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            m = box_mask(boxes[k], h, w) if boxes[k] is not None else None
            use_bg = m is not None and (~m).mean() >= MIN_BG_FRACTION and m.any()
            cam = np.median(flow[~m], axis=0) if use_bg else np.median(flow.reshape(-1, 2), axis=0)
            rmag = np.linalg.norm(flow - cam, axis=2)
            scale = 1.0 / (w * dt[k])                       # fraction of frame width per second
            cam_l.append(float(np.linalg.norm(cam)) * scale)
            per_l.append(float(rmag[m].mean()) * scale if m is not None and m.any() else np.nan)
            bg_l.append(float(rmag[~m].mean()) * scale if use_bg else np.nan)

        # ---- brightness over time (face box and background) ----
        fb, bb = [], []
        for k in range(n):
            g = grays[k]; h, w = g.shape
            if face_boxes[k] is not None:
                x0, y0, x1, y1 = face_boxes[k]
                crop = g[int(y0 * h):max(int(y0 * h) + 4, int(np.ceil(y1 * h))),
                         int(x0 * w):max(int(x0 * w) + 4, int(np.ceil(x1 * w)))]
                fb.append(float(crop.mean()) if crop.size else np.nan)
            else:
                fb.append(np.nan)
            if boxes[k] is not None:
                m = box_mask(boxes[k], h, w)
                bb.append(float(g[~m].mean()) if (~m).mean() >= MIN_BG_FRACTION else np.nan)
            else:
                bb.append(np.nan)

        # ---- non-rigid face motion: remove face position and size, then see how the shape changes ----
        sc = np.array([W, H], np.float32)
        aligned = []
        for k in range(n):
            if np.isfinite(face[k][0, 0]):
                p = face[k][:, :2] * sc
                s = np.linalg.norm(p[234] - p[454])
                aligned.append((p - p.mean(0)) / s if s > 1e-3 else None)
            else:
                aligned.append(None)
        nr = [float(np.linalg.norm(aligned[k + 1] - aligned[k], axis=1).mean()) / dt[k]
              for k in range(n - 1) if aligned[k] is not None and aligned[k + 1] is not None]

        return {
            "flow_camera": nmean(cam_l),
            "flow_person_resid": nmean(per_l),
            "flow_bg_resid": nmean(bg_l),
            "face_nonrigid_motion": nmean(nr),
            "face_brightness_flicker": cv(fb),
            "bg_brightness_flicker": cv(bb),
        }


def process(new_id, fps):
    try:
        stem = Path(new_id).stem
        files = sorted((FRAMES_DIR / stem).glob("frame_*.jpg"))[:N_FRAMES]
        if len(files) < N_FRAMES:
            return new_id, "error: frames missing", {}
        z = np.load(LM_DIR / f"{stem}.npz")
        face, pose = z["face"].astype(np.float32), z["pose"].astype(np.float32)
        W, H = [int(v) for v in z["size"]]
        grays = []
        for p in files:
            fr = cv2.imread(str(p))
            if fr is None:
                return new_id, "error: unreadable frame", {}
            grays.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, max(1, int(160 * H / W)))))
        t = sample_times(N_FRAMES, fps)
        return new_id, "ok", compute_extra(grays, face, pose, W, H, t)
    except Exception as e:
        return new_id, f"error: {e}", {}


def main():
    import pandas as pd
    ok_ids = pd.read_csv(FEATURES_W25).query("status == 'ok'")["new_id"].tolist()
    man = pd.read_csv(MANIFEST, usecols=["new_id", "fps"])
    fps_map = {k: (float(v) if 1 <= float(v) <= 240 else 30.0) for k, v in zip(man["new_id"], man["fps"])}

    done = set()
    if OUT_CSV.exists():
        done = {r["new_id"] for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")) if r["status"] == "ok"}
    todo = [v for v in ok_ids if v not in done]
    args = [a for a in sys.argv[1:] if a.isdigit()]
    limit = int(args[0]) if args else TEST_LIMIT
    if limit:
        todo = todo[:limit]
        print(f"TEST RUN: limited to {limit} videos")
    workers = 1 if IN_JUPYTER else NUM_WORKERS
    print(f"Videos in window set: {len(ok_ids)} | already done: {len(done)} | to process: {len(todo)} | workers: {workers}")

    cols = ["new_id", "status"] + NEW_FEATURES
    is_new = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if is_new:
            wr.writeheader()
        if workers <= 1:
            for v in tqdm(todo):
                vid, status, feats = process(v, fps_map.get(v, 30.0))
                wr.writerow({"new_id": vid, "status": status, **feats}); f.flush()
        else:
            with ProcessPoolExecutor(workers) as ex:
                futs = [ex.submit(process, v, fps_map.get(v, 30.0)) for v in todo]
                for fut in tqdm(as_completed(futs), total=len(futs)):
                    vid, status, feats = fut.result()
                    wr.writerow({"new_id": vid, "status": status, **feats}); f.flush()

    df = pd.read_csv(OUT_CSV).drop_duplicates("new_id", keep="last")
    df.to_csv(OUT_CSV, index=False)
    print("\nStatus counts:\n", df["status"].value_counts().to_string())
    print("\nMissing % per new feature (ok videos only):")
    print((df[df["status"] == "ok"][NEW_FEATURES].isna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
