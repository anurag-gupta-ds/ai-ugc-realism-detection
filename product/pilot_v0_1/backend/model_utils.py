"""
model_utils.py
Core pipeline: video -> frames -> MediaPipe features -> XGBoost score (shown)
                                                       -> GNN score (logged only)

Mirrors the exact feature calculation used to train the pilot-100 models
(normalized eye_openness, calibrated blink threshold, same 15 statistical
features, same graph structure for GNN).
"""

import os
import csv
import pickle
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

XGBOOST_MODEL_PATH = os.path.join(MODELS_DIR, "xgboost_pilot_v1.pkl")
GNN_MODEL_PATH = os.path.join(MODELS_DIR, "gnn_pilot_v1.pt")
FACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_landmarker.task")
POSE_MODEL_PATH = os.path.join(MODELS_DIR, "pose_landmarker.task")

LOG_PATH = os.path.join(BASE_DIR, "predictions_log.csv")

# ---------------------------------------------------------------------------
# MediaPipe setup (downloads task files once if not already present)
# ---------------------------------------------------------------------------
import urllib.request

def _ensure_mediapipe_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    if not os.path.exists(FACE_MODEL_PATH):
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
            FACE_MODEL_PATH)
    if not os.path.exists(POSE_MODEL_PATH):
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
            POSE_MODEL_PATH)

_ensure_mediapipe_models()

BaseOptions = python.BaseOptions
VisionRunningMode = vision.RunningMode

_face_landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1))

_pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE))

# Key landmark indices (same as training)
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374
MOUTH_TOP, MOUTH_BOTTOM = 13, 14
NOSE_TIP = 1
LEFT_CHEEK, RIGHT_CHEEK = 234, 454

BLINK_THRESHOLD = 0.0155  # calibrated during pilot EDA (10th percentile)

FEATURE_COLS = [
    "total_frames", "face_detection_rate", "pose_detection_rate",
    "eye_openness_mean", "eye_openness_std", "blink_rate",
    "mouth_open_mean", "mouth_open_std", "head_yaw_mean", "head_yaw_std",
    "shoulder_diff_mean", "shoulder_diff_std", "wrist_l_motion", "wrist_r_motion",
    "has_face_data"
]

# ---------------------------------------------------------------------------
# Load trained models (once, at import time)
# ---------------------------------------------------------------------------
xgb_model = joblib.load(XGBOOST_MODEL_PATH)

POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32)
]
FACE_KEY_POINTS = [159, 145, 386, 374, 13, 14, 1, 234, 454]
FACE_CONNECTIONS = [(159,145),(386,374),(13,14),(1,234),(1,454),(159,1),(386,1)]

class RealismGNN(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=32):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.fc = nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

gnn_model = RealismGNN()
gnn_model.load_state_dict(torch.load(GNN_MODEL_PATH, map_location="cpu"))
gnn_model.eval()


# ---------------------------------------------------------------------------
# Step 1: Frame extraction (same logic as pilot pipeline)
# ---------------------------------------------------------------------------
def extract_frames(video_path, target_fps=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 0:
        video_fps = 25
    interval = max(int(video_fps // target_fps), 1)

    frames = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % interval == 0:
            frames.append(frame)
        i += 1
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Step 2: Per-frame feature extraction (normalized, matches training v2)
# ---------------------------------------------------------------------------
def get_frame_features(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    face_result = _face_landmarker.detect(mp_image)
    pose_result = _pose_landmarker.detect(mp_image)

    features = {
        "face_detected": 0, "pose_detected": 0,
        "eye_openness": None, "mouth_open": None, "head_yaw": None,
        "shoulder_diff": None, "wrist_l_x": None, "wrist_l_y": None,
        "wrist_r_x": None, "wrist_r_y": None,
    }
    face_landmarks_raw = None
    pose_landmarks_raw = None

    if face_result.face_landmarks:
        lm = face_result.face_landmarks[0]
        features["face_detected"] = 1
        face_width = abs(lm[234].x - lm[454].x)

        left_eye = abs(lm[159].y - lm[145].y)
        right_eye = abs(lm[386].y - lm[374].y)
        raw_eye_openness = (left_eye + right_eye) / 2

        features["eye_openness"] = raw_eye_openness / face_width if face_width > 0 else None
        features["mouth_open"] = abs(lm[13].y - lm[14].y) / face_width if face_width > 0 else None
        features["head_yaw"] = (abs(lm[1].x - lm[234].x) - abs(lm[1].x - lm[454].x)) / face_width if face_width > 0 else None
        face_landmarks_raw = [(p.x, p.y, p.z) for p in lm]

    if pose_result.pose_landmarks:
        lm = pose_result.pose_landmarks[0]
        features["pose_detected"] = 1
        features["shoulder_diff"] = abs(lm[11].y - lm[12].y)
        features["wrist_l_x"], features["wrist_l_y"] = lm[15].x, lm[15].y
        features["wrist_r_x"], features["wrist_r_y"] = lm[16].x, lm[16].y
        pose_landmarks_raw = [(p.x, p.y, p.z) for p in lm]

    return features, face_landmarks_raw, pose_landmarks_raw


# ---------------------------------------------------------------------------
# Step 3: Aggregate frame features into one statistical vector (Path A)
# ---------------------------------------------------------------------------
def build_statistical_vector(frames):
    per_frame_features = []
    landmark_sequence = []

    for frame in frames:
        feats, face_lm, pose_lm = get_frame_features(frame)
        per_frame_features.append(feats)
        landmark_sequence.append({"face": face_lm, "pose": pose_lm})

    if not per_frame_features:
        return None, landmark_sequence

    df = pd.DataFrame(per_frame_features)
    total_frames = len(df)

    row = {
        "total_frames": total_frames,
        "face_detection_rate": df["face_detected"].mean(),
        "pose_detection_rate": df["pose_detected"].mean(),
        "eye_openness_mean": df["eye_openness"].mean(),
        "eye_openness_std": df["eye_openness"].std(),
        "blink_rate": (df["eye_openness"] < BLINK_THRESHOLD).sum() / max(total_frames, 1),
        "mouth_open_mean": df["mouth_open"].mean(),
        "mouth_open_std": df["mouth_open"].std(),
        "head_yaw_mean": df["head_yaw"].mean(),
        "head_yaw_std": df["head_yaw"].std(),
        "shoulder_diff_mean": df["shoulder_diff"].mean(),
        "shoulder_diff_std": df["shoulder_diff"].std(),
    }

    wrist_l = df[["wrist_l_x", "wrist_l_y"]].dropna().values
    wrist_r = df[["wrist_r_x", "wrist_r_y"]].dropna().values
    row["wrist_l_motion"] = np.mean(np.linalg.norm(np.diff(wrist_l, axis=0), axis=1)) if len(wrist_l) > 1 else 0
    row["wrist_r_motion"] = np.mean(np.linalg.norm(np.diff(wrist_r, axis=0), axis=1)) if len(wrist_r) > 1 else 0

    row["has_face_data"] = 1 if row["face_detection_rate"] > 0.1 else 0

    return row, landmark_sequence


# ---------------------------------------------------------------------------
# Step 4: Build GNN graph from the same landmark sequence (Path B)
# ---------------------------------------------------------------------------
def get_averaged_landmarks(landmark_sequence):
    face_frames = [f['face'] for f in landmark_sequence if f['face'] is not None]
    pose_frames = [f['pose'] for f in landmark_sequence if f['pose'] is not None]
    avg_face = np.mean(np.array(face_frames), axis=0) if face_frames else None
    avg_pose = np.mean(np.array(pose_frames), axis=0) if pose_frames else None
    return avg_face, avg_pose


def build_graph(avg_face, avg_pose):
    face_node_coords = avg_face[FACE_KEY_POINTS] if avg_face is not None else np.zeros((len(FACE_KEY_POINTS), 3))
    pose_node_coords = avg_pose if avg_pose is not None else np.zeros((33, 3))
    all_nodes = np.vstack([face_node_coords, pose_node_coords])
    x = torch.tensor(all_nodes, dtype=torch.float)

    face_idx_map = {orig_idx: new_idx for new_idx, orig_idx in enumerate(FACE_KEY_POINTS)}
    face_edges = [(face_idx_map[a], face_idx_map[b]) for a, b in FACE_CONNECTIONS]
    pose_offset = len(FACE_KEY_POINTS)
    pose_edges = [(a + pose_offset, b + pose_offset) for a, b in POSE_CONNECTIONS]
    all_edges = face_edges + pose_edges
    edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()

    return Data(x=x, edge_index=edge_index, batch=torch.zeros(x.shape[0], dtype=torch.long))


# ---------------------------------------------------------------------------
# Step 5: Logging (GNN predictions never shown to the user, only logged)
# ---------------------------------------------------------------------------
def log_prediction(video_name, xgb_score, gnn_score):
    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "video_name", "xgboost_score", "gnn_score"])
        writer.writerow([datetime.now().isoformat(), video_name, xgb_score, gnn_score])


# ---------------------------------------------------------------------------
# Main entry point — called by the FastAPI endpoint
# ---------------------------------------------------------------------------
def predict_realism(video_path, video_name="uploaded_video"):
    """
    Runs the full pipeline on one video file and returns the result dict.
    XGBoost score is the one shown to the user.
    GNN score is computed and logged, never returned/displayed.
    """
    frames = extract_frames(video_path, target_fps=5)
    if not frames:
        return {"error": "Could not read video or no frames extracted."}

    stat_row, landmark_sequence = build_statistical_vector(frames)
    if stat_row is None:
        return {"error": "No usable frames found in this video."}

    # XGBoost prediction (Path A) - this is what gets shown
    X = pd.DataFrame([stat_row])[FEATURE_COLS]
    xgb_score = float(xgb_model.predict(X)[0])
    xgb_score = max(1.0, min(5.0, xgb_score))  # clamp to valid 1-5 range

    # GNN prediction (Path B) - computed but only logged, never shown
    avg_face, avg_pose = get_averaged_landmarks(landmark_sequence)
    gnn_score = None
    if avg_face is not None or avg_pose is not None:
        graph = build_graph(avg_face, avg_pose)
        with torch.no_grad():
            gnn_out = gnn_model(graph.x, graph.edge_index, graph.batch)
            gnn_score = float(gnn_out.item())

    log_prediction(video_name, xgb_score, gnn_score)

    return {
        "realism_score": round(xgb_score, 2),
        "face_detection_rate": round(stat_row["face_detection_rate"], 3),
        "pose_detection_rate": round(stat_row["pose_detection_rate"], 3),
        "total_frames_analyzed": stat_row["total_frames"],
    }