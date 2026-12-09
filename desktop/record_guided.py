"""
뽀득 퀘스트 - 성능평가용 가이드 녹화기 (정답 라벨 자동 생성)

화면 안내에 따라 손씻기 1~6단계 + 기타(0) 동작을 정해진 시간만큼 수행하면
  - 원본 영상 (좌우반전/오버레이 없음)          : recordings/<세션>_laptop.mp4
  - (옵션) 두 번째 카메라(RealSense) 원본 영상 : recordings/<세션>_realsense.mp4
  - 프레임별 정답 라벨                          : recordings/<세션>_labels.csv
를 동시에 저장합니다. 두 카메라는 같은 루프에서 읽으므로 프레임 번호가 일치합니다.

예시:
  python record_guided.py --subject s1                       # 내장캠만
  python record_guided.py --subject s1 --realsense           # 내장캠 + RealSense(pyrealsense2)
  python record_guided.py --subject s1 --cam2 1              # 내장캠 + 두 번째 카메라(UVC 인덱스 1)
  python record_guided.py --subject s1 --reps 2 --step-sec 8 --shuffle

키: SPACE 시작, Q/ESC 중단(중단해도 그때까지 녹화된 건 저장)
라벨: -1 = 준비 구간(평가 제외), 0 = 기타/전환, 1~6 = WHO 손씻기 단계
"""
import argparse
import csv
import os
import random
import sys
import time
from datetime import datetime

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

STEP_NAMES = {
    0: "Other / free motion (not a wash step)",
    1: "STEP 1  Palm to palm",
    2: "STEP 2  Palm over dorsum (both sides)",
    3: "STEP 3  Fingers interlaced",
    4: "STEP 4  Backs of fingers",
    5: "STEP 5  Rotational thumb (both)",
    6: "STEP 6  Fingertips to palm (both)",
}


def open_cv_camera(index, w, h, fps):
    backends = [cv2.CAP_DSHOW] if sys.platform.startswith("win") else []
    if sys.platform == "darwin":
        backends = [cv2.CAP_AVFOUNDATION]
    backends.append(cv2.CAP_ANY)
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


class CvCam:
    def __init__(self, index, w, h, fps):
        self.cap = open_cv_camera(index, w, h, fps)
        if self.cap is None:
            raise RuntimeError(f"카메라 {index} 를 열 수 없습니다")

    def read(self):
        ok, f = self.cap.read()
        return f if ok else None

    def release(self):
        self.cap.release()


class RealSenseCam:
    def __init__(self, w, h, fps):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        self.pipe.start(cfg)

    def read(self):
        frames = self.pipe.wait_for_frames(5000)
        c = frames.get_color_frame()
        return np.asanyarray(c.get_data()).copy() if c else None

    def release(self):
        self.pipe.stop()


class ThreadedCam:
    """카메라별 스레드에서 계속 읽어 최신 프레임 보관 -> 두 카메라가 서로의 fps를 깎지 않음"""
    def __init__(self, cam):
        import threading
        self.cam, self.frame, self.seq = cam, None, 0
        self.lock, self.cv = threading.Lock(), threading.Condition()
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.running:
            f = self.cam.read()
            if f is None:
                continue
            with self.cv:
                self.frame, self.seq = f, self.seq + 1
                self.cv.notify_all()

    def wait_new(self, last_seq, timeout=2.0):
        with self.cv:
            self.cv.wait_for(lambda: self.seq > last_seq, timeout)
            return self.frame, self.seq

    def latest(self):
        with self.cv:
            return self.frame

    def release(self):
        self.running = False
        self.th.join(timeout=2)
        self.cam.release()


def compose_view(main_disp, cams, frames=None):
    """내장캠 화면 오른쪽에 나머지 카메라(RealSense) 미리보기를 나란히 붙임"""
    h = main_disp.shape[0]
    panels = [main_disp]
    for name, cam in cams.items():
        if name == "laptop":
            continue
        f = frames.get(name) if frames else cam.latest()
        if f is None:
            f = np.zeros_like(main_disp)
            put(f, "NO SIGNAL", (20, h // 2), 1.2, (0, 0, 255), 3)
        else:
            f = cv2.flip(f, 1)
            if f.shape[0] != h:
                f = cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h))
        f = f.copy()
        put(f, f"{name} (seq {cam.seq})", (15, h - 20), 0.6, (0, 255, 255), 2)
        panels.append(f)
    return np.hstack(panels) if len(panels) > 1 else main_disp


def build_schedule(args):
    """(label, duration_sec) 리스트"""
    sched = [(-1, args.ready_sec)]
    for _ in range(args.reps):
        steps = list(range(1, 7))
        if args.shuffle:
            random.shuffle(steps)
        for s in steps:
            sched.append((s, args.step_sec))
            sched.append((0, args.other_sec))
    return sched


def put(img, text, org, scale=0.8, color=(255, 255, 255), th=2):
    th = max(th, 2)
    x, y = org
    cv2.rectangle(img, (x - 4, y - int(28 * scale) - 4),
                  (x + int(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0]) + 4, y + 8),
                  (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="s1", help="피험자/세션 이름 (파일명에 사용)")
    ap.add_argument("--camera", type=int, default=0, help="내장캠 인덱스")
    ap.add_argument("--realsense", action="store_true", help="pyrealsense2로 RealSense 컬러 동시 녹화")
    ap.add_argument("--cam2", type=int, default=None, help="두 번째 카메라를 일반 웹캠(UVC) 인덱스로 열기")
    ap.add_argument("--cam2-name", default="realsense")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--step-sec", type=float, default=6.0, help="각 단계 수행 시간")
    ap.add_argument("--other-sec", type=float, default=3.0, help="단계 사이 기타/전환 동작 시간")
    ap.add_argument("--ready-sec", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=1, help="6단계 반복 횟수")
    ap.add_argument("--shuffle", action="store_true", help="단계 순서 무작위")
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "recordings"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    session = f"{args.subject}_{datetime.now():%m%d_%H%M%S}"

    cams = {"laptop": CvCam(args.camera, args.width, args.height, args.fps)}
    try:
        if args.realsense:
            cams[args.cam2_name] = RealSenseCam(args.width, args.height, args.fps)
        elif args.cam2 is not None:
            cams[args.cam2_name] = CvCam(args.cam2, args.width, args.height, args.fps)
    except Exception as e:
        print(f"[경고] 두 번째 카메라 열기 실패: {e}\n       내장캠만 녹화합니다.")

    # 첫 프레임으로 실제 해상도 확인 후 스레드 캡처 시작
    first = {k: c.read() for k, c in cams.items()}
    cams = {k: ThreadedCam(c) for k, c in cams.items() if first[k] is not None}
    seq = 0

    win = "Ppoddeuk - Guided Recording"
    # 대기 화면
    while True:
        f, seq = cams["laptop"].wait_new(seq)
        if f is None:
            continue
        disp = cv2.flip(f, 1)
        put(disp, "Press SPACE to start recording", (20, 40), 0.8, (0, 255, 255))
        put(disp, f"cams: {', '.join(cams)} | session: {session}", (20, 75), 0.55)
        cv2.imshow(win, compose_view(disp, cams))
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            break
        if k in (ord("q"), ord("Q"), 27):
            return

    writers = {}
    for name in cams:
        h, w = first[name].shape[:2]
        path = os.path.join(args.out, f"{session}_{name}.mp4")
        writers[name] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

    sched = build_schedule(args)
    bounds = np.cumsum([d for _, d in sched])
    total = bounds[-1]
    rows = []
    t0 = time.time()
    idx = 0
    aborted = False

    while True:
        # 내장캠 새 프레임 기준으로 루프, 두 번째 카메라는 그 시점의 최신 프레임
        f, seq = cams["laptop"].wait_new(seq)
        frames = {"laptop": f}
        frames.update({k: c.latest() for k, c in cams.items() if k != "laptop"})
        if any(v is None for v in frames.values()):
            continue
        t = time.time() - t0
        if t >= total:
            break
        seg = int(np.searchsorted(bounds, t, side="right"))
        label, dur = sched[seg]
        remain = bounds[seg] - t

        for k, f in frames.items():
            writers[k].write(f)
        rows.append((idx, round(t, 4), label))
        idx += 1

        disp = cv2.flip(frames["laptop"], 1)
        h, w = disp.shape[:2]
        if label == -1:
            put(disp, "GET READY...", (20, 50), 1.1, (0, 255, 255), 3)
        else:
            color = (0, 255, 0) if label > 0 else (0, 200, 255)
            put(disp, STEP_NAMES[label], (20, 50), 0.9, color, 2)
        put(disp, f"{remain:4.1f}s", (w - 110, 50), 1.0, (255, 255, 255), 2)
        if seg + 1 < len(sched):
            put(disp, f"next: {STEP_NAMES[sched[seg + 1][0]]}", (20, h - 50), 0.55, (200, 200, 200), 1)
        cv2.rectangle(disp, (0, h - 15), (int(w * t / total), h), (0, 255, 0), -1)
        put(disp, f"REC {idx} frames | {idx / max(t, 1e-6):.1f} fps", (20, h - 25), 0.5, (0, 0, 255), 1)
        cv2.circle(disp, (w - 140, 42), 8, (0, 0, 255), -1)
        cv2.imshow(win, compose_view(disp, cams, frames))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), ord("Q"), 27):
            aborted = True
            break

    for wr in writers.values():
        wr.release()
    for c in cams.values():
        c.release()
    cv2.destroyAllWindows()

    label_path = os.path.join(args.out, f"{session}_labels.csv")
    with open(label_path, "w", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(["frame", "time_s", "label"])
        wr.writerows(rows)

    elapsed = rows[-1][1] if rows else 0
    real_fps = len(rows) / max(elapsed, 1e-6)
    print(f"\n[완료]{' (중단됨)' if aborted else ''} {len(rows)} frames, 실제 {real_fps:.1f} fps")
    for name in writers:
        print(f"  영상 : {os.path.join(args.out, f'{session}_{name}.mp4')}")
    print(f"  라벨 : {label_path}")
    if real_fps < args.fps * 0.8:
        print(f"[주의] 실제 녹화 fps({real_fps:.1f})가 목표({args.fps})보다 낮습니다. "
              f"모델의 30프레임 윈도우가 더 긴 시간을 보게 되니 조명을 밝게 하거나 해상도를 낮춰 보세요.")


if __name__ == "__main__":
    main()
