"""Run the v2 built-in camera predictor and the guided handwashing game."""
import argparse
import time
import webbrowser
from pathlib import Path

import cv2

from scoring import GuidedSession
from start_gate import MAX_FRAME_GAP, TRACKING_GRACE_SECONDS, StartGate, palm_status
from video_capture import BUILT_IN_CAMERA_NAME, BUILT_IN_SOURCE, REALSENSE_SOURCE
from ws_bridge import Broadcaster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clf", choices=("rf", "lstm"), required=True)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--ipad", metavar="LAN_IP", help="Use RealSense and serve the game on this LAN address")
    args = parser.parse_args()
    source = REALSENSE_SOURCE if args.ipad else BUILT_IN_SOURCE
    camera_name = "RealSense" if args.ipad else "Webcam"
    if args.ipad:
        import pyrealsense2 as rs
        if not rs.context().query_devices().size():
            parser.exit(1, "RealSense를 USB로 연결한 뒤 다시 실행해주세요.\n")

    if args.clf == "rf":
        from realtime_rf_test import run_realtime_test
        model_name = "RF v2"
    else:
        from realtime_lstm_test import run_realtime_test
        model_name = "LSTM v2"

    session = GuidedSession(conf_th=0.20, tracking_grace_sec=TRACKING_GRACE_SECONDS, side_min_sec=3.0)
    gate = StartGate()
    last_frame = None
    last_send = 0.0
    last_prepare = None
    last_hand_count = 0
    preview_enabled = True

    with Broadcaster(Path(__file__).with_name("game4.html"), bind_host=args.ipad or "127.0.0.1", ipad=bool(args.ipad)) as bridge:
        def show_game():
            print(f"{model_name} · {camera_name} · {bridge.origin}", flush=True)
            if args.ipad:
                print(f"아이패드를 같은 Wi-Fi에 연결하고 Safari에서 여세요: {bridge.origin}", flush=True)
            if not args.no_browser:
                webbrowser.open(bridge.origin)

        def publish_preview(frame):
            if not preview_enabled or not bridge.connected.is_set():
                return
            height, width = frame.shape[:2]
            preview = cv2.resize(frame, (480, round(height * 480 / width)), interpolation=cv2.INTER_AREA)
            preview = cv2.flip(preview, 1)
            ok, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 74])
            if ok:
                bridge.publish_preview(jpeg.tobytes())

        def update_game(prediction, confidence, landmarks, scores, frame, reset_predictor, *, probabilities=None):
            nonlocal last_frame, last_send, last_prepare, last_hand_count, preview_enabled
            now = time.monotonic()
            if not bridge.connected.is_set():
                last_frame = None
                last_prepare = None
                gate.reset()
                return
            gap = now - last_frame if last_frame is not None else 0.0
            dt = min(gap, 0.2) if probabilities is not None or gap <= MAX_FRAME_GAP else 0.0
            last_frame = now
            height, width = frame.shape[:2]
            valid = landmarks.any(axis=(1, 2))
            prepare = None

            if bridge.reset_requested.is_set():
                bridge.reset_requested.clear()
                session.reset()
                gate.reset()
                reset_predictor()

            if session.phase == "idle":
                statuses = [
                    palm_status(hand, score, side, height / width)
                    for side, (hand, score) in enumerate(zip(landmarks, scores))
                ]
                ready = all(status == "ready" for status in statuses)
                progress, countdown, started, grace = gate.update(ready, now)
                prepare = {
                    "hands": ["ready", "ready"] if grace else statuses,
                    "progress": round(progress, 3),
                    "countdown": countdown,
                }
                if started:
                    session.start()
                    reset_predictor()
                    gate.reset()
                    prepare = None
                state = session.state()
            else:
                step_confidence = probabilities[session.required] if probabilities is not None else None
                state = session.update(
                    prediction, confidence, bool(valid.any()), dt=dt, frame_gap=gap,
                    step_confidence=step_confidence,
                )

            detected_count = int(valid.sum())
            if detected_count or not state["tracking"]:
                last_hand_count = detected_count
            preview_enabled = state["phase"] != "finished"
            phase_key = (state["phase"], tuple(prepare["hands"]), prepare["countdown"]) if prepare else (state["phase"],)
            if now - last_send < 0.045 and phase_key == last_prepare:
                return
            last_send, last_prepare = now, phase_key
            hands = [
                hand[:, :2].round(4).tolist() if present else None
                for hand, present in zip(landmarks, valid)
            ]
            state.update(model=model_name, hands=hands, hand_count=last_hand_count, prepare=prepare)
            bridge.publish(state)

        run_realtime_test(source=source, on_ready=show_game, on_frame=update_game, on_preview=publish_preview)


if __name__ == "__main__":
    main()
