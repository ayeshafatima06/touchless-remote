# Touchless Remote: Gesture-Based Volume and Brightness Control

A real-time computer vision system that maps hand-pinch gestures, captured via webcam, to system audio volume and display brightness — no physical contact required.

## How It Works

1. **Hand tracking** — MediaPipe's HandLandmarker detects 21 landmarks per hand and classifies it as left or right.
2. **Gesture signal** — The distance between thumb tip and index fingertip is measured and normalized against hand size, producing a scale-invariant pinch value.
3. **Smoothing** — An exponential moving average filters the signal to remove frame-to-frame jitter.
4. **Actuation** — The smoothed value is mapped to 0–100% and sent to the OS via native APIs.

| Hand | Controls |
|---|---|
| Right | System volume |
| Left | Screen brightness |

Closed pinch → minimum. Open pinch → maximum.

## Dependencies

- `opencv-python` — webcam capture and display
- `mediapipe` — hand landmark detection
- `pycaw` — Windows system volume control
- `comtypes` — required by pycaw
- `screen-brightness-control` — display brightness control

## Installation & Usage

```bash
pip install -r requirements.txt
python gesture_control.py
```

Press `q` to quit. A small hand-tracking model (~10 MB) downloads automatically on first run.

## Notes

- Windows only (volume control uses the Windows Core Audio API).
- Brightness control requires driver support and may not work on all external monitors.
