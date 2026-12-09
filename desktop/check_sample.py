"""Offline integration check. Run on the supplied crop, without camera access."""
from pathlib import Path
import argparse
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clf", choices=["lstm", "rf"], default="lstm")
    args = parser.parse_args()
    if args.clf == "lstm":
        from realtime_lstm_test import HandWashLSTMPredictor
        net = HandWashLSTMPredictor()
    else:
        from realtime_rf_test import HandWashRFPredictor, RF_MODEL_PATH
        net = HandWashRFPredictor(RF_MODEL_PATH, 30)
    conf = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=(ROOT/"hand_landmarker.task").read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    cap = cv2.VideoCapture(str(ROOT.parent/"samples"/"sink.mp4"))
    n = seen = count = 0
    try:
        with vision.HandLandmarker.create_from_options(conf) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                img = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB))
                result = hands.detect_for_video(img, round(n * 1000 / cap.get(cv2.CAP_PROP_FPS)))
                pts = np.zeros((2, 21, 3), np.float32)
                for side, points in zip(result.handedness, result.hand_landmarks):
                    pts[int(side[0].category_name != "Left")] = [[p.x, p.y, p.z] for p in points]
                n += 1
                seen += int(pts.any())
                label, prob, scores = net.update_and_predict(pts)
                if n >= 30:
                    assert len(scores) == 7 and np.isfinite(scores).all()
                    assert np.isclose(sum(scores), 1, atol=1e-4)
                    count += 1
        if not count or not seen:
            raise RuntimeError(f"frames={n}, frames with a hand={seen}, windows={count}")
        print(f"PASS {args.clf} | frames={n}, with hands={seen}, windows={count}, classes=7")
        print("Pipeline check only. The clip has no ground truth.")
    finally:
        cap.release()

if __name__ == "__main__":
    main()

