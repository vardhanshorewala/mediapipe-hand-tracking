import cv2
import mediapipe as mp
import numpy as np
import sys
import os

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
# Colors: BGR
RIGHT_COLOR = (0, 100, 255)   # orange-red
LEFT_COLOR  = (255, 100, 0)   # blue
CONN_THICKNESS = 2
LM_RADIUS = 4
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Hand landmark connections (same topology as legacy API)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (5, 9), (9, 10), (10, 11), (11, 12),      # middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # ring
    (13, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (0, 17),                                   # palm base
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def draw_hand(frame: np.ndarray, landmarks, color: tuple, label: str, w: int, h: int):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, CONN_THICKNESS, cv2.LINE_AA)

    for x, y in pts:
        cv2.circle(frame, (x, y), LM_RADIUS, color, -1, cv2.LINE_AA)

    # Bounding box + label
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1 = max(0, min(xs) - 10), max(0, min(ys) - 10)
    x2, y2 = min(w - 1, max(xs) + 10), min(h - 1, max(ys) + 10)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    cv2.putText(frame, label, (x1, y1 - 8), FONT, 0.7, color, 2, cv2.LINE_AA)


def process(input_path: str, output_path: str) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {input_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000 / fps)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                for landmarks, handedness_list in zip(result.hand_landmarks, result.handedness):
                    label = handedness_list[0].display_name  # "Left" or "Right"
                    color = RIGHT_COLOR if label == "Right" else LEFT_COLOR
                    draw_hand(frame, landmarks, color, label, width, height)

            out.write(frame)
            frame_idx += 1
            if frame_idx % 30 == 0:
                pct = 100 * frame_idx / total if total > 0 else 0
                print(f"\r  {frame_idx}/{total} frames  ({pct:.1f}%)", end="", flush=True)

    cap.release()
    out.release()
    print(f"\nDone → {output_path}")


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else "input.mp4"
    outp = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(inp)[0] + "_tracked.mp4"
    process(inp, outp)
