import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from video_capture import BUILT_IN_SOURCE, REALSENSE_SOURCE, LatestCameraFrames, open_capture


# ==========================================
# 1. 설정 및 상수 (275차원 학습 모델과 동일하게 유지)
# ==========================================
# 275차원(825차원 요약)으로 새로 학습해 저장한 RF 모델 파일 경로를 지정하세요
RF_MODEL_PATH = str(Path(__file__).resolve().parent / "models_exp/rf_CondA_Public.pkl")
MP_MODEL_PATH = str(Path(__file__).resolve().parent / "hand_landmarker.task")
WINDOW_SIZE = 30  # 30프레임(약 1초) 구간 요약

CLASS_NAMES = {
    0: "0: Other / Transition",
    1: "1: Palm to palm",
    2: "2: Palm over dorsum",
    3: "3: Fingers interlaced",
    4: "4: Backs of fingers",
    5: "5: Rotational thumb",
    6: "6: Fingertips to palm",
}

FINGER_JOINTS = [(1, 2, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
PAIR_KEYPOINTS = [4, 8, 9, 12, 16, 20]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


# ==========================================
# 2. 단일 프레임 특징 추출기 (275차원 + 결측 보간)
# ==========================================
class RealtimeFeatureExtractor:
    def __init__(self, max_gap: int = 5):
        self.prev_flat_coords = np.zeros(126, dtype=np.float32)
        self.max_gap = max_gap
        self.last_valid = [None, None]
        self.gap_count = [0, 0]

    def _interpolate_frame(self, frame_lms: np.ndarray) -> np.ndarray:
        """손 겹침 시 최대 5프레임까지 직전 유효 좌표를 유지합니다."""
        filled = frame_lms.copy()
        for h in range(2):
            if np.any(filled[h] != 0):
                self.last_valid[h] = filled[h].copy()
                self.gap_count[h] = 0
            else:
                if self.last_valid[h] is not None and self.gap_count[h] < self.max_gap:
                    filled[h] = self.last_valid[h]
                    self.gap_count[h] += 1
                else:
                    self.last_valid[h] = None
        return filled

    def extract_frame_feature(self, frame_lms: np.ndarray) -> np.ndarray:
        """
        frame_lms: (2, 21, 3) -> [0]=Left, [1]=Right
        반환: (275,) 특징 벡터 [coords(126) + dists(6) + angles(10) + palm_normals(7) + velocity(126)]
        """
        interp_lms = self._interpolate_frame(frame_lms)
        left = interp_lms[0]
        right = interp_lms[1]
        left_valid = np.any(left != 0)
        right_valid = np.any(right != 0)

        norm_lms = np.zeros((2, 21, 3), dtype=np.float32)

        # 1) 양손 상대 위치 보존 정규화 (126,)
        if left_valid or right_valid:
            if left_valid and right_valid:
                origin = (left[0] + right[0]) / 2.0
                scale = (np.linalg.norm(left[9] - left[0]) + np.linalg.norm(right[9] - right[0])) / 2.0
            elif left_valid:
                origin = left[0]
                scale = np.linalg.norm(left[9] - left[0])
            else:
                origin = right[0]
                scale = np.linalg.norm(right[9] - right[0])

            if scale < 1e-6:
                scale = 1.0

            if left_valid:
                norm_lms[0] = (left - origin) / scale
            if right_valid:
                norm_lms[1] = (right - origin) / scale

        flat_coords = norm_lms.reshape(-1)

        # 2) 양손 주요 관절 간 거리 (6,)
        inter_dists = np.full(len(PAIR_KEYPOINTS), -1.0, dtype=np.float32)
        if left_valid and right_valid:
            for idx, kp in enumerate(PAIR_KEYPOINTS):
                inter_dists[idx] = np.linalg.norm(norm_lms[0, kp] - norm_lms[1, kp])

        # 3) 손가락 관절 각도 (10,)
        angles = np.zeros((2, len(FINGER_JOINTS)), dtype=np.float32)
        for h in range(2):
            hand = norm_lms[h]
            if not np.any(hand != 0):
                continue
            for f_idx, (p1, p2, p3) in enumerate(FINGER_JOINTS):
                v1 = hand[p1] - hand[p2]
                v2 = hand[p3] - hand[p2]
                denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
                angles[h, f_idx] = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        flat_angles = angles.reshape(-1)

        # 4) 손바닥 법선 벡터 및 내적 (7,) -> 1·2단계 구분 핵심 특징
        palm_feats = np.zeros(7, dtype=np.float32)
        n_left = np.zeros(3, dtype=np.float32)
        n_right = np.zeros(3, dtype=np.float32)

        if left_valid:
            cross_l = np.cross(norm_lms[0, 17] - norm_lms[0, 0], norm_lms[0, 5] - norm_lms[0, 0])
            norm_l = np.linalg.norm(cross_l)
            if norm_l > 1e-6:
                n_left = cross_l / norm_l

        if right_valid:
            cross_r = np.cross(norm_lms[1, 5] - norm_lms[1, 0], norm_lms[1, 17] - norm_lms[1, 0])
            norm_r = np.linalg.norm(cross_r)
            if norm_r > 1e-6:
                n_right = cross_r / norm_r

        dot_val = float(np.dot(n_left, n_right)) if (left_valid and right_valid) else 0.0
        palm_feats[0:3] = n_left
        palm_feats[3:6] = n_right
        palm_feats[6] = dot_val

        # 5) 직전 프레임 대비 속도/변화량 (126,)
        velocity = flat_coords - self.prev_flat_coords
        self.prev_flat_coords = flat_coords.copy()

        return np.concatenate([flat_coords, inter_dists, flat_angles, palm_feats, velocity], axis=0)


# ==========================================
# 3. Random Forest 실시간 추론 클래스 (825차원 입력)
# ==========================================
class HandWashRFPredictor:
    def __init__(self, model_path: str = RF_MODEL_PATH, window_size: int = WINDOW_SIZE):
        self.model = joblib.load(model_path)
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)
        self.feat_extractor = RealtimeFeatureExtractor()

    def reset(self):
        self.buffer.clear()
        self.feat_extractor = RealtimeFeatureExtractor()

    def update_and_predict(self, frame_lms: np.ndarray):
        """
        1프레임의 (2, 21, 3) 랜드마크를 받아 30프레임 통계 요약(825차원) 후 RF로 추론합니다.
        반환: (pred_class: int, confidence: float, probs: np.ndarray)
        """
        feat = self.feat_extractor.extract_frame_feature(frame_lms)
        self.buffer.append(feat)

        if len(self.buffer) < self.window_size:
            return 0, 0.0, np.zeros(7, dtype=np.float32)

        win_feat = np.array(self.buffer, dtype=np.float32)  # (30, 275)

        # 학습 때와 동일하게 평균, 표준편차, 시작-끝 변화량 계산 (275 * 3 = 825차원)
        feat_mean = np.mean(win_feat, axis=0)
        feat_std = np.std(win_feat, axis=0)
        feat_delta = win_feat[-1] - win_feat[0]
        rf_vec = np.concatenate([feat_mean, feat_std, feat_delta], axis=0).reshape(1, -1)

        probs_raw = self.model.predict_proba(rf_vec)[0]

        full_probs = np.zeros(7, dtype=np.float32)
        for cls_idx, prob in zip(self.model.classes_, probs_raw):
            full_probs[int(cls_idx)] = prob

        pred_class = int(np.argmax(full_probs))
        confidence = float(full_probs[pred_class])
        return pred_class, confidence, full_probs


def draw_landmarks_on_frame(frame: np.ndarray, frame_lms: np.ndarray):
    h, w, _ = frame.shape
    colors = [(255, 180, 0), (0, 200, 255)]

    for hand_idx in range(2):
        hand = frame_lms[hand_idx]
        if not np.any(hand != 0):
            continue

        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand]
        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, pts[s], pts[e], colors[hand_idx], 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 255, 0), -1)


# ==========================================
# 4. 실시간 카메라 / 영상 테스트 실행부
# ==========================================
def run_realtime_test(source=BUILT_IN_SOURCE, *, on_ready=None, on_frame=None, on_preview=None):
    """Run on the laptop camera, an explicit camera source, or a saved video."""
    predictor = HandWashRFPredictor(RF_MODEL_PATH, WINDOW_SIZE)

    base_options = python.BaseOptions(model_asset_buffer=Path(MP_MODEL_PATH).read_bytes())
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = open_capture(source)
    with ExitStack() as stack:
        stack.callback(cv2.destroyAllWindows)
        stack.callback(cap.release)
        if not cap.isOpened():
            raise RuntimeError(f"카메라 또는 영상을 열 수 없습니다: {source}")

        detector = stack.enter_context(vision.HandLandmarker.create_from_options(options))
        if on_ready is not None:
            on_ready()
        start_time = time.monotonic()
        prev_frame_time = start_time
        timestamp_ms = -1

        frames = stack.enter_context(LatestCameraFrames(cap, on_preview)) if on_preview is not None else cap
        while cap.isOpened():
            ret, frame = frames.read()
            if not ret:
                break

            if source in (BUILT_IN_SOURCE, REALSENSE_SOURCE) or isinstance(source, int):
                frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = max(timestamp_ms + 1, int((time.monotonic() - start_time) * 1000))
            results = detector.detect_for_video(mp_image, timestamp_ms)

            frame_lms = np.zeros((2, 21, 3), dtype=np.float32)
            hands_detected = False
            hand_scores = [0.0, 0.0]

            if results.hand_landmarks and results.handedness:
                hands_detected = True
                for hand_lms, handedness_list in zip(results.hand_landmarks, results.handedness):
                    label = handedness_list[0].category_name
                    hand_idx = 0 if label == "Left" else 1
                    hand_scores[hand_idx] = handedness_list[0].score
                    for lm_idx, lm in enumerate(hand_lms):
                        frame_lms[hand_idx, lm_idx] = [lm.x, lm.y, lm.z]

            pred_class, conf, _ = predictor.update_and_predict(frame_lms)
            if on_frame is not None:
                on_frame(pred_class, conf, frame_lms, hand_scores, frame, predictor.reset)

            curr_time = time.monotonic()
            fps = 1.0 / max(curr_time - prev_frame_time, 1e-6)
            prev_frame_time = curr_time

            draw_landmarks_on_frame(frame, frame_lms)

            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (540, 115), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

            buf_len = len(predictor.buffer)
            if buf_len < WINDOW_SIZE:
                status_text = f"[RF-825D] Buffering frames... ({buf_len}/{WINDOW_SIZE})"
                color = (200, 200, 200)
            elif not hands_detected:
                status_text = "[RF-825D] No hands detected (Hold)"
                color = (100, 100, 255)
            else:
                status_text = f"[RF] {CLASS_NAMES[pred_class]} ({conf * 100:.1f}%)"
                color = (0, 255, 0) if pred_class != 0 else (0, 220, 255)

            cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
            cv2.putText(frame, f"FPS: {fps:.1f} | Press 'Q' to quit", (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("Ppoddeuk Quest - Random Forest Realtime Test (825D)", frame)
            if cv2.waitKey(1) & 0xFF in [ord("q"), ord("Q")]:
                break


if __name__ == "__main__":
    run_realtime_test()
