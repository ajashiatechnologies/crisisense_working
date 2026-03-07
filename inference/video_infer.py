import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.append(PROJECT_ROOT)

import cv2
import torch
import numpy as np
import torch.nn.functional as F
from models.csrnet import CSRNet
from shared_state import latest_metrics
from event_log import add_event   # SAFE import

# ================= GPU =================
torch.backends.cudnn.benchmark = True

# ================= CONFIG =================
MODEL_PATH = os.path.join(PROJECT_ROOT, "csrnet_shanghaiA.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FRAME_SKIP = 1
FLOW_INTERVAL = 6
HEATMAP_INTERVAL = 4
FLOW_RESIZE = (320, 240)
HEATMAP_ALPHA = 0.6
SMOOTHING_ALPHA = 0.75

WEBCAM_FLOW_INTERVAL = 12
WEBCAM_SMOOTHING = 0.90
WEBCAM_CHAOS_THRESHOLD = 1.6
WEBCAM_MIN_PEOPLE = 3

HISTORY_LENGTH = 20
CHAOS_SCORE_THRESHOLD = 0.9
HIGH_DENSITY_COUNT = 500

# ================= LOAD MODEL =================
model = CSRNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("Model loaded on", DEVICE)

# =================================================
# =============== VIDEO FILE ======================
# =================================================
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    prev_label = None

    smoothed_count = None
    prev_gray = None
    chaos_history = []
    cached_heatmap = None
    frame_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            continue

        h, w, _ = frame.shape

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (512, 512))
        img = torch.from_numpy(img / 255.).float().permute(2,0,1).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            dmap = model(img)
            dmap = F.interpolate(dmap, size=(h, w), mode="bilinear", align_corners=False)
            raw = dmap.sum().item()

            smoothed_count = raw if smoothed_count is None else (
                SMOOTHING_ALPHA * smoothed_count + (1 - SMOOTHING_ALPHA) * raw
            )

        crowd_count = int(smoothed_count)
        density_map = dmap.squeeze().cpu().numpy()

        chaos = 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_id % FLOW_INTERVAL == 0 and prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                cv2.resize(prev_gray, FLOW_RESIZE),
                cv2.resize(gray, FLOW_RESIZE),
                None, 0.5, 2, 15, 2, 5, 1.1, 0
            )
            chaos = np.var(flow)
            chaos_history.append(chaos)
            if len(chaos_history) > HISTORY_LENGTH:
                chaos_history.pop(0)

        prev_gray = gray

        risk = 60 if np.mean(chaos_history) > CHAOS_SCORE_THRESHOLD else 0
        if crowd_count > HIGH_DENSITY_COUNT:
            risk += 40

        risk = min(100, risk)
        label = "NORMAL" if risk < 30 else "WARNING" if risk < 60 else "DANGER"

        if prev_label != label:
            add_event("RISK", f"Risk changed to {label}", "danger" if label == "DANGER" else "warning")
            prev_label = label

        latest_metrics.update({
            "count": crowd_count,
            "risk": risk,
            "risk_label": label
        })

        if cached_heatmap is None or frame_id % HEATMAP_INTERVAL == 0:
            norm = density_map / density_map.max() if density_map.max() > 0 else density_map
            cached_heatmap = cv2.applyColorMap((norm*255).astype(np.uint8), cv2.COLORMAP_JET)

        yield cv2.addWeighted(frame, 1-HEATMAP_ALPHA, cached_heatmap, HEATMAP_ALPHA, 0)

    cap.release()

# =================================================
# ============ RAW WEBCAM (NO AI) =================
# =================================================
def process_webcam_raw(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Cannot access webcam")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        yield frame

    cap.release()

# =================================================
# ============ WEBCAM WITH DETECTION ===============
# =================================================
def process_webcam(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    smoothed_count = None
    prev_gray = None
    chaos_history = []
    cached_heatmap = None
    frame_id = 0
    prev_label = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        h, w, _ = frame.shape

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (512, 512))
        img = torch.from_numpy(img / 255.).float().permute(2,0,1).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            dmap = model(img)
            dmap = F.interpolate(dmap, size=(h, w), mode="bilinear", align_corners=False)
            raw = dmap.sum().item()

            smoothed_count = raw if smoothed_count is None else (
                WEBCAM_SMOOTHING * smoothed_count + (1 - WEBCAM_SMOOTHING) * raw
            )

        crowd_count = int(smoothed_count)
        density_map = dmap.squeeze().cpu().numpy()

        chaos = 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_id % WEBCAM_FLOW_INTERVAL == 0 and prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                cv2.resize(prev_gray, FLOW_RESIZE),
                cv2.resize(gray, FLOW_RESIZE),
                None, 0.5, 2, 15, 2, 5, 1.1, 0
            )
            chaos = np.var(flow)
            chaos_history.append(chaos)
            if len(chaos_history) > HISTORY_LENGTH:
                chaos_history.pop(0)

        prev_gray = gray

        risk = 60 if (crowd_count >= WEBCAM_MIN_PEOPLE and np.mean(chaos_history) > WEBCAM_CHAOS_THRESHOLD) else 0
        label = "DANGER" if risk >= 60 else "NORMAL"

        if prev_label != label:
            add_event("CCTV", f"Live risk changed to {label}", "danger")
            prev_label = label

        latest_metrics.update({
            "count": crowd_count,
            "risk": risk,
            "risk_label": label
        })

        if cached_heatmap is None or frame_id % HEATMAP_INTERVAL == 0:
            norm = density_map / density_map.max() if density_map.max() > 0 else density_map
            cached_heatmap = cv2.applyColorMap((norm*255).astype(np.uint8), cv2.COLORMAP_JET)

        yield cv2.addWeighted(frame, 1-HEATMAP_ALPHA, cached_heatmap, HEATMAP_ALPHA, 0)

    cap.release()
