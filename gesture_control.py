"""
Touchless Remote — Gesture-based System Volume & Brightness Control
--------------------------------------------------------------------
Left hand pinch  (thumb + index finger) -> sets Windows system VOLUME
Right hand pinch (thumb + index finger) -> sets screen BRIGHTNESS

Press 'q' in the camera window to quit.

Requires Windows (uses pycaw for real system volume) and a laptop
webcam. See requirements.txt for the packages you need to install.

Uses MediaPipe's current Tasks API (HandLandmarker). Newer mediapipe
releases removed the old `mp.solutions` API, so this version downloads
a small hand-tracking model file (~10MB, one time, needs internet) and
uses the supported replacement instead.
"""

import math
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand-tracking model (one-time, ~10 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


# ---- system volume (Windows) ----
try:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    HAVE_VOLUME = True
except Exception:
    HAVE_VOLUME = False

# ---- screen brightness ----
try:
    import screen_brightness_control as sbc
    HAVE_BRIGHTNESS = True
except Exception:
    HAVE_BRIGHTNESS = False


def get_volume_interface():
    device = AudioUtilities.GetSpeakers()
    # Newer pycaw (20251023+) exposes the volume interface directly as a
    # property. Older pycaw releases needed device.Activate(...) instead —
    # this handles both so the script keeps working either way.
    if hasattr(device, "EndpointVolume"):
        return device.EndpointVolume
    interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def pinch_to_norm(ratio, lo=0.18, hi=1.15):
    """Map a thumb-to-index distance ratio (normalized by hand size)
    to a 0..1 control value. Pinched closed -> ~0, open wide -> ~1."""
    n = (ratio - lo) / (hi - lo)
    return max(0.0, min(1.0, n))


def main():
    ensure_model()

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = None
    # DirectShow (CAP_DSHOW) is far more reliable than the default MSMF
    # backend on many Windows setups, where MSMF can "open" successfully
    # but then fail to deliver frames.
    for backend, backend_name in [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "MSMF"), (cv2.CAP_ANY, "default")]:
        test_cap = cv2.VideoCapture(0, backend)
        if test_cap.isOpened():
            ok, _ = test_cap.read()
            if ok:
                cap = test_cap
                print(f"Camera opened using {backend_name} backend.")
                break
        test_cap.release()

    if cap is None:
        print("Could not open webcam with any backend.")
        print("Close any other app using the camera (Zoom, Teams, Camera app,")
        print("browser video calls) and try again. Also check Windows Settings")
        print("> Privacy & security > Camera, and allow desktop apps access.")
        sys.exit(1)

    volume_ctrl = None
    if HAVE_VOLUME:
        try:
            volume_ctrl = get_volume_interface()
        except Exception as e:
            print(f"Volume control unavailable: {e}")
            volume_ctrl = None
    else:
        print("pycaw not installed — volume control disabled. See requirements.txt.")

    if not HAVE_BRIGHTNESS:
        print("screen_brightness_control not installed — brightness control disabled.")

    # smoothing state
    smooth_vol = 0.5
    smooth_bri = 0.5
    SMOOTH = 0.25

    last_bri_set_time = 0
    BRI_SET_INTERVAL = 0.15  # seconds; brightness hardware calls are slow, throttle them

    print("Touchless remote running. Left hand = volume, Right hand = brightness.")
    print("Press 'q' in the video window to quit.")

    start_time = time.time()
    consecutive_failures = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            consecutive_failures += 1
            if consecutive_failures > 30:
                print("Lost connection to the webcam (30 failed reads in a row). Exiting.")
                break
            time.sleep(0.03)
            continue
        consecutive_failures = 0

        frame = cv2.flip(frame, 1)  # mirror view so it feels natural
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        vol_pct = int(smooth_vol * 100)
        bri_pct = int(smooth_bri * 100)

        if results.hand_landmarks and results.handedness:
            for lm, handed in zip(results.hand_landmarks, results.handedness):
                label = handed[0].category_name  # 'Left' or 'Right'

                # draw connections + joints manually
                pts = [(p.x * w, p.y * h) for p in lm]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, (int(pts[a][0]), int(pts[a][1])),
                              (int(pts[b][0]), int(pts[b][1])), (0, 200, 0), 1)
                for p in pts:
                    cv2.circle(frame, (int(p[0]), int(p[1])), 2, (0, 220, 0), -1)

                thumb_tip = pts[4]
                index_tip = pts[8]
                wrist = pts[0]
                middle_mcp = pts[9]

                hand_span = distance(wrist, middle_mcp) or 1.0
                ratio = distance(thumb_tip, index_tip) / hand_span
                norm = pinch_to_norm(ratio)

                color = (60, 180, 255) if label == "Left" else (230, 210, 60)
                cv2.line(frame, (int(thumb_tip[0]), int(thumb_tip[1])),
                          (int(index_tip[0]), int(index_tip[1])), color, 2)
                cv2.circle(frame, (int(thumb_tip[0]), int(thumb_tip[1])), 6, color, -1)
                cv2.circle(frame, (int(index_tip[0]), int(index_tip[1])), 6, color, -1)

                if label == "Left":
                    smooth_vol += (norm - smooth_vol) * SMOOTH
                    vol_pct = int(smooth_vol * 100)
                    if volume_ctrl is not None:
                        try:
                            volume_ctrl.SetMasterVolumeLevelScalar(smooth_vol, None)
                        except Exception:
                            pass

                elif label == "Right":
                    smooth_bri += (norm - smooth_bri) * SMOOTH
                    bri_pct = int(smooth_bri * 100)
                    now = time.time()
                    if HAVE_BRIGHTNESS and (now - last_bri_set_time) > BRI_SET_INTERVAL:
                        try:
                            sbc.set_brightness(bri_pct)
                            last_bri_set_time = now
                        except Exception:
                            pass

        # HUD text
        cv2.putText(frame, f"Volume (L): {vol_pct}%", (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 180, 255), 2)
        cv2.putText(frame, f"Brightness (R): {bri_pct}%", (16, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 210, 60), 2)
        cv2.putText(frame, "Press 'q' to quit", (16, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Touchless Remote - Gesture Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()