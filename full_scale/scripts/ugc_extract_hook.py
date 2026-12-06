"""
ugc_extract_hook.py

Connects a brand-new video to stage5_final_system.ipynb.

It REUSES the functions from feature_extraction_w25.py and extra_features_w25.py, so a new video gets
exactly the same feature maths as the 2,379 training clips (no second copy of the formulas that could drift).

Put this file in the same folder as feature_extraction_w25.py and extra_features_w25.py
(default: D:\\UGC_Project). Then, in the notebook:

    r = analyze_video(r"C:\\path\\to\\video.mp4"); print(render_report(r))

What it does, in the same order as the training pipeline:
  1. samples frames exactly like frame_extraction.py (first 15 s, 5 fps, 960 px long side, JPEG quality 92)
  2. runs MediaPipe face + pose on every sampled frame
  3. features from the FIRST 25 frames: compute_features() + compute_extra()
  4. saves landmarks: first 25 frames (for ST-GCN) and all frames, up to 15 s (for the timeline)
  5. returns (row, lm_first_path, lm_full_path), which is what analyze() expects
"""
import os, sys
from pathlib import Path
import numpy as np
import cv2

BASE    = Path(os.environ.get("UGC_BASE", r"D:\UGC_Project"))
SCRIPTS = Path(os.environ.get("UGC_SCRIPTS", str(BASE)))
try:
    HERE = Path(__file__).resolve().parent
except NameError:                      # running inside a notebook cell: no __file__
    HERE = Path.cwd()
for p_ in (str(SCRIPTS), str(HERE)):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import feature_extraction_w25 as fe        # compute_features, run_mediapipe, sample_times, init_worker
import extra_features_w25 as ex            # compute_extra

OUT_ROOT    = BASE / "new_video_analysis"
MAX_SECONDS  = 15      # frame_extraction.py reads only the first 15 s (MAX_SEC)
MAX_SIDE     = 960     # frame_extraction.py downscales the long side to 960 px (INTER_AREA)
JPEG_QUALITY = 92      # frame_extraction.py saves frames as .jpg at quality 92: same compression round trip (0 = skip)
N_MIN       = 9                 # about 2 seconds at 5 fps (one frame of tolerance for rounding)
N_FIRST     = fe.MAX_FRAMES     # 25 frames = 5 seconds, same window as features_w25.csv
_ready = False
progress_cb = None            # set by the web app: progress_cb(percent, message); it may raise to stop the analysis


def _p(pct, msg):
    if progress_cb is not None:
        progress_cb(pct, msg)


def shrink(fr):
    """Identical to frame_extraction.shrink()."""
    h, w = fr.shape[:2]
    sc = MAX_SIDE / max(h, w)
    return cv2.resize(fr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else fr


def read_frames(video_path, max_seconds=MAX_SECONDS, jpeg_q=JPEG_QUALITY):
    """Same loop as frame_extraction.extract(): first 15 s, step/nxt rule, shrink, JPEG round trip. Returns (frames, source_fps)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:           # same fallback as the training scripts
        fps = 30.0
    step, max_read = fps / fe.TARGET_FPS, int(max_seconds * fps)
    frames, i, nxt = [], 0, 0.0
    while i < max_read:
        ok, fr = cap.read()
        if not ok:
            break
        if i >= nxt - 1e-6:
            fr = shrink(fr)
            if jpeg_q:                                          # training frames went through a .jpg file
                ok2, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_q)])
                if ok2:
                    fr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            frames.append(fr); nxt += step
        i += 1
    cap.release()
    return frames, float(fps)


def _save_lm(path, face, pose, W, H):
    np.savez_compressed(path, face=face.astype(np.float16), pose=pose.astype(np.float16),
                        fps=fe.TARGET_FPS, size=np.array([W, H]))


def extract(video_path, features=None, out_dir=None, max_seconds=MAX_SECONDS):
    """Returns (row, lm_first_npz, lm_full_npz). `features` = the notebook's FEATURES list (used only to check nothing is missing)."""
    global _ready
    if not _ready:
        fe.init_worker(); _ready = True                          # loads the MediaPipe face + pose models once
    video_path = Path(video_path)
    _p(12, "Reading video frames")
    frames, fps = read_frames(video_path, max_seconds)
    if len(frames) < N_MIN:
        raise ValueError(f"video too short: about {len(frames) / fe.TARGET_FPS:.1f} s, need at least 2 seconds.")
    n_use = min(len(frames), N_FIRST)                            # clips of 2 to 5 s use all their frames, longer clips the first 5 s
    short = n_use < N_FIRST
    _p(20, "Finding face and body landmarks")
    H, W = frames[0].shape[:2]
    fl, pl = [], []
    for s in range(0, len(frames), 8):                           # chunks of 8 frames: same result, lets us report progress
        f_, p_ = fe.run_mediapipe(frames[s:s + 8]); fl.append(f_); pl.append(p_)
        _p(20 + 50 * min(s + 8, len(frames)) / len(frames), "Finding face and body landmarks")
    face, pose = np.concatenate(fl), np.concatenate(pl)
    _p(72, "Measuring motion and face features")
    face1, pose1 = face[:n_use], pose[:n_use]
    grays = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, max(1, int(160 * H / W)))) for f in frames[:n_use]]
    t = fe.sample_times(n_use, fps)

    row = fe.compute_features(face1, pose1, W, H, grays, t)      # base features, float32 landmarks (as in training)
    # training computed the extra features from the SAVED float16 landmarks, so round-trip them the same way
    f16, p16 = face1.astype(np.float16).astype(np.float32), pose1.astype(np.float16).astype(np.float32)
    row.update(ex.compute_extra(grays, f16, p16, W, H, t))
    row["short_clip"] = bool(short)

    if short:                                                    # the ST-GCN and the timeline need a full 5 s window: XGBoost only
        lm_first = lm_full = None
    else:
        out_dir = Path(out_dir) if out_dir else OUT_ROOT / video_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        lm_first, lm_full = out_dir / "landmarks_first25.npz", out_dir / "landmarks_full.npz"
        _save_lm(lm_first, face1, pose1, W, H)
        _save_lm(lm_full, face, pose, W, H)

    _p(85, "Scoring, explaining and building advice")
    if features is not None:
        missing = [c for c in features if c not in row]
        if missing:
            print(f"WARNING: {len(missing)} model features not produced by the extraction (treated as missing): {missing}")
    return row, lm_first, lm_full
