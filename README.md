# MediaPipe Hand Tracking

Processes a video and outputs an annotated MP4 with left and right hands highlighted in different colors using MediaPipe's Hand Landmarker.

- **Right hand** — orange-red
- **Left hand** — blue

Draws 21 landmarks, bone connections, bounding box, and Left/Right label per hand.

## Setup

```bash
pip install mediapipe opencv-python
curl -L "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o hand_landmarker.task
```

## Usage

```bash
python3 hand_track.py input.mp4 output.mp4
```

Both arguments are optional and default to `input.mp4` → `input_tracked.mp4`.

## Requirements

- Python 3.8+
- mediapipe >= 0.10
- opencv-python
