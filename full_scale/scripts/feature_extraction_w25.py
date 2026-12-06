import csv, os, sys, urllib.request, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, cv2, mediapipe as mp
from tqdm import tqdm

BASE         = Path(os.environ.get("UGC_BASE", r"D:\UGC_Project"))   # set UGC_BASE to your project folder
FRAMES_DIR   = BASE / "frames_full"
FRAMES_LOG   = FRAMES_DIR / "frames_log.csv"
OUT_DIR      = BASE / "features_full"
LM_DIR       = OUT_DIR / "landmarks_w25"
MODEL_DIR    = BASE / "models"
FEATURES_CSV = OUT_DIR / "features_w25.csv"           # new file, the old features_raw.csv stays
MANIFEST     = BASE / "renamed_private" / "manifest.csv"

TARGET_FPS    = 5        # must match frame_extraction.py
MAX_FRAMES    = 25    # use first 25 frames per video
NUM_WORKERS   = 4        # use 2 if the PC lags, or 1 to run sequentially (e.g. in Jupyter)
TEST_LIMIT    = None     # set to 10 for a test run inside Jupyter
VIS_THRESH    = 0.5      # ignore pose joints below this visibility
FROZEN_THRESH = 0.5      # mean gray diff (0-255) below this = frozen frame

FACE_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

FEATURE_NAMES = [
    "total_frames", "face_detection_rate", "pose_detection_rate",
    "eye_openness_mean", "eye_openness_std", "blink_rate",
    "mouth_open_mean", "mouth_open_std", "head_yaw_mean", "head_yaw_std",
    "shoulder_diff_mean", "shoulder_diff_std", "wrist_l_motion", "wrist_r_motion",
    "has_face_data",
    "motion_jerk", "frozen_frame_ratio", "head_pitch_std",
    "smile_intensity", "optical_flow_mag", "torso_lean_angle",
]

_face = _pose = None
_FPS = {}

def init_worker():
    global _face, _pose
    cv2.setNumThreads(1)
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    _face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODEL_DIR / "face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_faces=1))
    _pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODEL_DIR / "pose_landmarker_lite.task")),
        running_mode=vision.RunningMode.IMAGE))

def get_fps(new_id):
    # Reconstructs each video's real fps from manifest.csv so frame-timing math
    # below isn't just assuming a fixed 5fps gap (fixes the leak #3 class-correlated noise)
    global _FPS
    if not _FPS:
        import pandas as pd
        d = pd.read_csv(MANIFEST, usecols=["new_id", "fps"])
        _FPS = dict(zip(d["new_id"], d["fps"]))
    f = float(_FPS.get(new_id, 30.0))
    return f if 1 <= f <= 240 else 30.0

def sample_times(n, fps):
    # Rebuilds the exact frame timestamps frame_extraction.py used when it picked
    # frames at TARGET_FPS - same step/nxt logic, just replayed here without reading the video.
    step, nxt, i, idx = fps / TARGET_FPS, 0.0, 0, []
    while len(idx) < n:
        if i >= nxt - 1e-6:
            idx.append(i); nxt += step
        i += 1
    return np.array(idx) / fps

def nmean(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan

def nstd(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.std()) if x.size > 1 else np.nan

def run_mediapipe(frames):
    T = len(frames)
    face = np.full((T, 478, 3), np.nan, np.float32)
    pose = np.full((T, 33, 4), np.nan, np.float32)
    for t, fr in enumerate(frames):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        f = _face.detect(img)
        if f.face_landmarks:
            face[t] = [(p.x, p.y, p.z) for p in f.face_landmarks[0]]
        p_ = _pose.detect(img)
        if p_.pose_landmarks:
            pose[t] = [(p.x, p.y, p.z, p.visibility) for p in p_.pose_landmarks[0]]
    return face, pose

def compute_features(face, pose, W, H, grays, t):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T, sc = len(face), np.array([W, H], np.float32)
        F = {"total_frames": T}
        F["face_detection_rate"] = float(np.isfinite(face[:, 0, 0]).mean())
        F["pose_detection_rate"] = float(np.isfinite(pose[:, 0, 0]).mean())
        F["has_face_data"] = int(F["face_detection_rate"] > 0.1)

        # ---- face: pixel units, normalized by face width (aspect-ratio safe) ----
        fp = face[:, :, :2] * sc
        fw = np.linalg.norm(fp[:, 234] - fp[:, 454], axis=1); fw = np.where(fw > 1e-3, fw, np.nan)
        eye = (np.abs(fp[:, 159, 1] - fp[:, 145, 1]) + np.abs(fp[:, 386, 1] - fp[:, 374, 1])) / 2 / fw
        mouth = np.abs(fp[:, 13, 1] - fp[:, 14, 1]) / fw
        yaw = (np.linalg.norm(fp[:, 1] - fp[:, 234], axis=1) - np.linalg.norm(fp[:, 1] - fp[:, 454], axis=1)) / fw
        eye_mid = (fp[:, 159, 1] + fp[:, 145, 1] + fp[:, 386, 1] + fp[:, 374, 1]) / 4
        fh = np.abs(fp[:, 152, 1] - eye_mid); fh = np.where(fh > 1e-3, fh, np.nan)
        pitch = (fp[:, 1, 1] - eye_mid) / fh
        smile = ((fp[:, 13, 1] + fp[:, 14, 1]) / 2 - (fp[:, 61, 1] + fp[:, 291, 1]) / 2) / fw
        v = eye[np.isfinite(eye)]
        F["eye_openness_mean"], F["eye_openness_std"] = nmean(eye), nstd(eye)
        F["blink_rate"] = float((v < 0.5 * np.median(v)).mean()) if v.size >= 3 else np.nan
        F["mouth_open_mean"], F["mouth_open_std"] = nmean(mouth), nstd(mouth)
        F["head_yaw_mean"], F["head_yaw_std"] = nmean(yaw), nstd(yaw)
        F["head_pitch_std"], F["smile_intensity"] = nstd(pitch), nmean(smile)

        # ---- pose: joints with low visibility are ignored ----
        pp, vis = pose[:, :, :2] * sc, pose[:, :, 3]
        def J(i):
            j = pp[:, i].copy(); j[~(vis[:, i] >= VIS_THRESH)] = np.nan; return j
        nose, ls, rs, lw, rw = J(0), J(11), J(12), J(15), J(16)
        sw = np.linalg.norm(ls - rs, axis=1)
        scale = np.nanmedian(sw) if np.isfinite(sw).any() else np.nan
        if not (scale > 1e-3):
            scale = np.nan
        sd = np.abs(ls[:, 1] - rs[:, 1]) / np.where(sw > 1e-3, sw, np.nan)
        F["shoulder_diff_mean"], F["shoulder_diff_std"] = nmean(sd), nstd(sd)

        # ---- motion, using REAL elapsed time between kept frames (not an assumed fixed gap) ----
        dt = np.diff(t)
        mot = lambda j: nmean(np.linalg.norm(np.diff(j, axis=0), axis=1) / dt) / scale   # per second
        F["wrist_l_motion"], F["wrist_r_motion"] = mot(lw), mot(rw)

        def jerk(j):
            d, tt = j / scale, t
            for _ in range(3):
                d, tt = np.diff(d, axis=0) / np.diff(tt)[:, None], (tt[:-1] + tt[1:]) / 2
            return nmean(np.linalg.norm(d, axis=1))
        js = [x for x in (jerk(nose), jerk(lw), jerk(rw)) if np.isfinite(x)]
        F["motion_jerk"] = float(np.mean(js)) if js else np.nan

        hip = (J(23) + J(24)) / 2; vec = (ls + rs) / 2 - hip
        F["torso_lean_angle"] = nmean(np.abs(np.degrees(np.arctan2(vec[:, 0], -vec[:, 1]))))

        # ---- motion between consecutive frames, also normalized by real dt ----
        diffs, mags = [], []
        for k, (a, b) in enumerate(zip(grays[:-1], grays[1:])):
            diffs.append(float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))))
            flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mags.append(float(np.mean(np.linalg.norm(flow, axis=2))) / a.shape[1] / dt[k])
        F["frozen_frame_ratio"] = float(np.mean(np.array(diffs) < FROZEN_THRESH)) if diffs else np.nan
        F["optical_flow_mag"] = nmean(mags)
        return F

def process(new_id):
    try:
        stem = Path(new_id).stem
        files = sorted((FRAMES_DIR / stem).glob("frame_*.jpg"))[:MAX_FRAMES]   # first 25 frames only
        if len(files) < MAX_FRAMES:
            return new_id, "too_short_window", {}
        frames = [f for f in (cv2.imread(str(p)) for p in files) if f is not None]
        if len(frames) < MAX_FRAMES:
            return new_id, "error: frames missing", {}
        H, W = frames[0].shape[:2]
        face, pose = run_mediapipe(frames)
        grays = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, max(1, int(160 * H / W)))) for f in frames]
        t = sample_times(len(frames), get_fps(new_id))
        feats = compute_features(face, pose, W, H, grays, t)
        np.savez_compressed(LM_DIR / f"{stem}.npz", face=face.astype(np.float16),
                            pose=pose.astype(np.float16), fps=TARGET_FPS, size=np.array([W, H]))
        return new_id, "ok", feats
    except Exception as e:
        return new_id, f"error: {e}", {}

def main():
    import pandas as pd
    for d in (OUT_DIR, LM_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for name, url in (("face_landmarker.task", FACE_URL), ("pose_landmarker_lite.task", POSE_URL)):
        if not (MODEL_DIR / name).exists():
            urllib.request.urlretrieve(url, MODEL_DIR / name)

    ok_ids = [r["new_id"] for r in csv.DictReader(open(FRAMES_LOG, encoding="utf-8")) if r["status"] == "ok"]
    done = set()
    if FEATURES_CSV.exists():
        done = {r["new_id"] for r in csv.DictReader(open(FEATURES_CSV, encoding="utf-8")) if r["status"] == "ok"}
    todo = [v for v in ok_ids if v not in done]

    args = [a for a in sys.argv[1:] if a.isdigit()]       # Command Prompt: python feature_extraction.py 10
    limit = int(args[0]) if args else TEST_LIMIT
    if limit:
        todo = todo[:limit]
        print(f"TEST RUN: limited to {limit} videos (set TEST_LIMIT = None for the full run)")

    print(f"Videos with frames: {len(ok_ids)} | already done: {len(done)} | to process: {len(todo)} | workers: {NUM_WORKERS}")

    cols = ["new_id", "status"] + FEATURE_NAMES
    is_new = not FEATURES_CSV.exists()
    with open(FEATURES_CSV, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if is_new:
            wr.writeheader()
        if NUM_WORKERS <= 1:                      # sequential mode, works in Jupyter
            init_worker()
            for v in tqdm(todo):
                vid, status, feats = process(v)
                wr.writerow({"new_id": vid, "status": status, **feats}); f.flush()
        else:                                      # parallel (Command Prompt)
            with ProcessPoolExecutor(NUM_WORKERS, initializer=init_worker) as ex:
                futs = [ex.submit(process, v) for v in todo]
                for fut in tqdm(as_completed(futs), total=len(futs)):
                    vid, status, feats = fut.result()
                    wr.writerow({"new_id": vid, "status": status, **feats}); f.flush()

    df = pd.read_csv(FEATURES_CSV).drop_duplicates("new_id", keep="last")
    df.to_csv(FEATURES_CSV, index=False)
    print("\nStatus counts:\n", df["status"].value_counts().to_string())
    print("\nMissing % per feature (ok videos only):")
    print((df[df["status"] == "ok"][FEATURE_NAMES].isna().mean() * 100).round(1).to_string())
    print("\nREMINDER for the training script (not handled here):")
    print("  - Drop columns ['source', 'class', 'total_frames', 'duration_used_s'] before training - they leak real/AI class")
    print("  - Report accuracy separately for vertical vs landscape videos (orientation also leaks class)")

if __name__ == "__main__":
    main()