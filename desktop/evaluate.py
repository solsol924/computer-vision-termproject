"""
뽀득 퀘스트 - 성능평가 스크립트 (제안서 평가 항목 대응)

 (1) 분류 성능 : Accuracy, Macro F1-score, Confusion Matrix   (RF vs LSTM, 카메라별)
 (2) 처리 성능 : 단계별 추론 지연시간(ms) 및 FPS               (실행한 기기 기준 -> Jetson에서 실행)

[오프라인 평가 - 녹화 영상 + 정답 라벨]
  python evaluate.py --dir recordings
  python evaluate.py --video recordings/s1_xxx_laptop.mp4 --models rf
[실시간 FPS 벤치마크 - 카메라 직접 (Jetson 실측용)]
  python evaluate.py --live --camera 0 --seconds 30

결과는 results/<시각>/ 폴더에 저장:
  summary.md, metrics.csv, timing.csv, cm_<model>_<camera>_<subset>.png,
  report_<model>_<camera>.txt, pred_<video>_<model>.csv

평가 구간 정의 (실시간 시스템이 매 프레임 화면에 띄우는 예측을 그대로 평가):
  - 프레임 t의 예측 = 직전 30프레임 윈도우(t-29..t) 결과, 정답 = 프레임 t의 라벨
  - all  : 라벨이 있는(-1 제외) 모든 프레임
  - pure : 30프레임 윈도우 전체가 같은 라벨인 프레임만 (단계 전환 직후 지연 영향 제외)
"""
import argparse
import csv
import glob
import json
import os
import platform
import sys
import time
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MP_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
WINDOW = 30
CLASS_SHORT = ["0 Other", "1 Palm-Palm", "2 Palm-Dorsum", "3 Interlaced",
               "4 Backs-Fingers", "5 Thumb-Rot", "6 Fingertips"]
WARMUP = 10  # 지연시간 통계에서 제외할 초기 프레임 수


# ------------------------------------------------------------------ 공통
def make_detector():
    opts = vision.HandLandmarkerOptions(
        # 한글 경로 대응: 파일을 바이트로 전달
        base_options=mp_python.BaseOptions(model_asset_buffer=open(MP_MODEL_PATH, "rb").read()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(opts)


def detect(detector, frame_bgr, ts_ms, mirror):
    if mirror:
        frame_bgr = cv2.flip(frame_bgr, 1)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
    lms = np.zeros((2, 21, 3), dtype=np.float32)
    n = 0
    if res.hand_landmarks and res.handedness:
        for hand, hd in zip(res.hand_landmarks, res.handedness):
            i = 0 if hd[0].category_name == "Left" else 1
            for j, lm in enumerate(hand):
                lms[i, j] = [lm.x, lm.y, lm.z]
            n += 1
    return lms, n


def make_predictor(name, rf_jobs, condition):
    folder, suffix = ("models_exp", "CondA_Public") if condition == "A" else ("models_campus", "CondB_Public")
    if name == "rf":
        from realtime_rf_test import HandWashRFPredictor
        p = HandWashRFPredictor(os.path.join(SCRIPT_DIR, folder, f"rf_{suffix}.pkl"), WINDOW)
        # 단일 샘플 실시간 추론은 스레드 1개가 훨씬 빠름 (n_jobs=-1 은 매 호출 스레드풀 오버헤드)
        p.model.set_params(n_jobs=rf_jobs)
        return p
    from realtime_lstm_test import HandWashLSTMPredictor
    return HandWashLSTMPredictor(os.path.join(SCRIPT_DIR, folder, f"lstm_{suffix}.pt"), WINDOW)


def available_models(requested, rf_jobs, condition):
    ok = []
    for m in requested:
        try:
            make_predictor(m, rf_jobs, condition)
            ok.append(m)
        except Exception as e:
            print(f"[경고] {m.upper()} 모델 로드 실패 -> 제외: {e}")
    return ok


def stats(arr):
    a = np.asarray(arr[WARMUP:] if len(arr) > WARMUP * 2 else arr, dtype=np.float64)
    if a.size == 0:
        return dict(mean=np.nan, p50=np.nan, p95=np.nan)
    return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)))


def device_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "mediapipe": getattr(mp, "__version__", "?"),
            "opencv": cv2.__version__}
    try:
        with open("/proc/device-tree/model") as f:  # Jetson 모델명
            info["board"] = f.read().strip("\x00\n ")
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch"] = "not installed"
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    return info


# ------------------------------------------------------------------ 라벨
def find_label_file(video):
    stem = os.path.splitext(video)[0]
    cands = [stem + "_labels.csv", stem + ".csv"]
    if "_" in os.path.basename(stem):
        cands.append(stem.rsplit("_", 1)[0] + "_labels.csv")
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def load_labels(path, n_frames, fps):
    """frame,label (프레임별)  또는  start_s,end_s,label (구간, 수동 라벨링용) 형식 지원"""
    labels = np.full(n_frames, -1, dtype=np.int64)
    with open(path, newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        return labels
    if "frame" in rows[0]:
        for r in rows:
            i = int(r["frame"])
            if 0 <= i < n_frames:
                labels[i] = int(r["label"])
    elif "start_s" in rows[0]:
        for r in rows:
            a = int(round(float(r["start_s"]) * fps))
            b = int(round(float(r["end_s"]) * fps))
            labels[max(a, 0):min(b, n_frames)] = int(r["label"])
    else:
        raise ValueError(f"라벨 형식을 알 수 없음: {path} (frame,label 또는 start_s,end_s,label)")
    return labels


def camera_of(video):
    stem = os.path.splitext(os.path.basename(video))[0]
    return stem.rsplit("_", 1)[-1] if "_" in stem else "video"


# ------------------------------------------------------------------ 오프라인 평가
def extract_landmarks(video, mirror):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lms_all, nh, mp_ms = [], [], []
    with make_detector() as det:
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = time.perf_counter()
            lms, n = detect(det, f, int(i * 1000 / fps), mirror)
            mp_ms.append((time.perf_counter() - t) * 1000)
            lms_all.append(lms)
            nh.append(n)
            i += 1
    cap.release()
    return np.array(lms_all), np.array(nh), np.array(mp_ms), fps


def run_model(name, lms_seq, rf_jobs, condition):
    p = make_predictor(name, rf_jobs, condition)
    preds = np.full(len(lms_seq), -1, dtype=np.int64)
    confs = np.zeros(len(lms_seq), dtype=np.float32)
    ms = []
    for i, lms in enumerate(lms_seq):
        t = time.perf_counter()
        pr, cf, _ = p.update_and_predict(lms)
        ms.append((time.perf_counter() - t) * 1000)
        if len(p.buffer) >= WINDOW:
            preds[i], confs[i] = pr, cf
    return preds, confs, np.array(ms)


def pure_mask(labels):
    m = np.zeros(len(labels), dtype=bool)
    for i in range(WINDOW - 1, len(labels)):
        w = labels[i - WINDOW + 1:i + 1]
        m[i] = w[0] >= 0 and np.all(w == w[0])
    return m


def save_cm(cm, title, path, normalize):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = cm.astype(float)
    if normalize:
        rs = data.sum(axis=1, keepdims=True)
        data = np.divide(data, rs, out=np.zeros_like(data), where=rs > 0)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(7), CLASS_SHORT, rotation=40, ha="right")
    ax.set_yticks(range(7), CLASS_SHORT)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thr = data.max() / 2 if data.max() > 0 else 0.5
    for r in range(7):
        for c in range(7):
            txt = f"{data[r, c]:.2f}" if normalize else f"{int(cm[r, c])}"
            ax.text(c, r, txt, ha="center", va="center", fontsize=8,
                    color="white" if data[r, c] > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def offline(args, out):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

    videos = list(args.video or [])
    if args.dir:
        videos += sorted(glob.glob(os.path.join(args.dir, "*.mp4")) + glob.glob(os.path.join(args.dir, "*.avi")))
    if not videos:
        sys.exit("[에러] 평가할 영상이 없습니다 (--dir 또는 --video)")

    models = available_models(args.models, args.rf_jobs, args.condition)
    if not models:
        sys.exit("[에러] 사용할 수 있는 모델이 없습니다")

    # (camera, model) -> 누적 y_true, y_pred, subset mask
    acc = {}
    timing = {m: {"model_ms": []} for m in models}
    timing["_mediapipe"] = {"mp_ms": []}
    per_video = []

    for v in videos:
        lab_path = find_label_file(v)
        if lab_path is None:
            print(f"[건너뜀] 라벨 파일 없음: {v}")
            continue
        cam = camera_of(v)
        print(f"\n[영상] {os.path.basename(v)}  (camera={cam})")
        t = time.time()
        lms, nh, mp_ms, fps = extract_landmarks(v, not args.no_mirror)
        labels = load_labels(lab_path, len(lms), fps)
        pm = pure_mask(labels)
        timing["_mediapipe"]["mp_ms"].append(mp_ms)
        print(f"   MediaPipe {len(lms)} frames, {time.time() - t:.1f}s, 손 검출률 {np.mean(nh > 0) * 100:.1f}%")

        for m in models:
            preds, confs, ms = run_model(m, lms, args.rf_jobs, args.condition)
            timing[m]["model_ms"].append(ms)
            valid = (labels >= 0) & (preds >= 0)
            for key in [(cam, m), ("ALL", m)]:
                d = acc.setdefault(key, {"y": [], "p": [], "pure": []})
                d["y"].append(labels[valid]); d["p"].append(preds[valid]); d["pure"].append(pm[valid])
            a = accuracy_score(labels[valid], preds[valid]) if valid.any() else float("nan")
            per_video.append((os.path.basename(v), cam, m, int(valid.sum()), a))
            print(f"   {m.upper():4s} acc(all)={a:.4f}  model {np.mean(ms[WARMUP:]):.2f} ms/frame")
            with open(os.path.join(out, f"pred_{os.path.splitext(os.path.basename(v))[0]}_{m}.csv"), "w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["frame", "label", "pred", "conf", "hands", "pure_window"])
                for i in range(len(lms)):
                    w.writerow([i, labels[i], preds[i], f"{confs[i]:.4f}", nh[i], int(pm[i])])

    # ---- 분류 지표
    metric_rows = []
    for (cam, m), d in sorted(acc.items(), key=lambda x: (x[0][0] != "ALL", x[0])):
        y, p, pu = np.concatenate(d["y"]), np.concatenate(d["p"]), np.concatenate(d["pure"])
        for subset, mask in [("all", np.ones_like(pu)), ("pure", pu)]:
            if mask.sum() == 0:
                continue
            yy, pp = y[mask], p[mask]
            present = sorted(set(yy.tolist()))
            accv = accuracy_score(yy, pp)
            f1 = f1_score(yy, pp, labels=present, average="macro", zero_division=0)
            metric_rows.append([cam, m, subset, int(mask.sum()), accv, f1])
            cm = confusion_matrix(yy, pp, labels=list(range(7)))
            np.savetxt(os.path.join(out, f"cm_{m}_{cam}_{subset}.csv"), cm, fmt="%d", delimiter=",")
            save_cm(cm, f"{m.upper()} | {cam} | {subset}  Acc={accv:.3f}  MacroF1={f1:.3f}",
                    os.path.join(out, f"cm_{m}_{cam}_{subset}.png"), normalize=True)
            save_cm(cm, f"{m.upper()} | {cam} | {subset} (counts)",
                    os.path.join(out, f"cm_{m}_{cam}_{subset}_counts.png"), normalize=False)
            if subset == "all":
                rep = classification_report(yy, pp, labels=list(range(7)), target_names=CLASS_SHORT,
                                            digits=4, zero_division=0)
                with open(os.path.join(out, f"report_{m}_{cam}.txt"), "w", encoding="utf-8") as fp:
                    fp.write(rep)

    with open(os.path.join(out, "metrics.csv"), "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["camera", "model", "subset", "n_frames", "accuracy", "macro_f1"])
        for r in metric_rows:
            w.writerow(r[:4] + [f"{r[4]:.4f}", f"{r[5]:.4f}"])

    # ---- 지연시간
    mp_all = np.concatenate(timing["_mediapipe"]["mp_ms"]) if timing["_mediapipe"]["mp_ms"] else np.array([])
    mp_s = stats(mp_all)
    time_rows = []
    for m in models:
        mm = np.concatenate(timing[m]["model_ms"]) if timing[m]["model_ms"] else np.array([])
        ms_s = stats(mm)
        total = mp_s["mean"] + ms_s["mean"]
        time_rows.append([m, mp_s["mean"], mp_s["p95"], ms_s["mean"], ms_s["p50"], ms_s["p95"], total, 1000 / total])
    write_timing(out, time_rows, "offline")
    write_summary(out, args, metric_rows, time_rows, per_video, "offline")


# ------------------------------------------------------------------ 실시간 벤치마크
def live(args, out):
    models = available_models(args.models, args.rf_jobs, args.condition)
    rows = []
    for m in models:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cap.isOpened():
            sys.exit(f"[에러] 카메라 {args.camera} 열기 실패")
        p = make_predictor(m, args.rf_jobs, args.condition)
        cap_ms, mp_ms, model_ms, loop_ms = [], [], [], []
        print(f"\n[LIVE] {m.upper()} {args.seconds}s 측정 중... (손을 화면에 두고 손씻기 동작)")
        with make_detector() as det:
            t_start = time.perf_counter()
            last = t_start
            last_ts = -1
            n = 0
            while time.perf_counter() - t_start < args.seconds:
                t0 = time.perf_counter()
                ok, f = cap.read()
                t1 = time.perf_counter()
                if not ok:
                    break
                ts = max(int((t1 - t_start) * 1000), last_ts + 1)
                last_ts = ts
                lms, _ = detect(det, f, ts, True)
                t2 = time.perf_counter()
                p.update_and_predict(lms)
                t3 = time.perf_counter()
                if args.show:
                    cv2.imshow("live-bench", cv2.flip(f, 1))
                    cv2.waitKey(1)
                now = time.perf_counter()
                cap_ms.append((t1 - t0) * 1000); mp_ms.append((t2 - t1) * 1000)
                model_ms.append((t3 - t2) * 1000); loop_ms.append((now - last) * 1000)
                last = now
                n += 1
            elapsed = time.perf_counter() - t_start
        cap.release()
        cv2.destroyAllWindows()
        mp_s, mo_s, lp_s = stats(mp_ms), stats(model_ms), stats(loop_ms)
        proc = mp_s["mean"] + mo_s["mean"]
        rows.append([m, mp_s["mean"], mp_s["p95"], mo_s["mean"], mo_s["p50"], mo_s["p95"], proc, 1000 / proc,
                     n / elapsed, stats(cap_ms)["mean"], lp_s["p95"]])
        print(f"   end-to-end {n / elapsed:.1f} FPS | MediaPipe {mp_s['mean']:.1f} ms | model {mo_s['mean']:.2f} ms")
    write_timing(out, rows, "live")
    write_summary(out, args, [], rows, [], "live")


# ------------------------------------------------------------------ 출력
TIME_HDR = ["model", "mediapipe_ms_mean", "mediapipe_ms_p95", "model_ms_mean", "model_ms_p50", "model_ms_p95",
            "processing_ms_mean", "processing_fps"]
LIVE_EXTRA = ["end_to_end_fps", "camera_read_ms_mean", "frame_interval_ms_p95"]


def write_timing(out, rows, mode):
    with open(os.path.join(out, f"timing_{mode}.csv"), "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(TIME_HDR + (LIVE_EXTRA if mode == "live" else []))
        for r in rows:
            w.writerow([r[0]] + [f"{x:.3f}" for x in r[1:]])


def write_summary(out, args, metric_rows, time_rows, per_video, mode):
    info = device_info()
    L = [f"# Ppoddeuk Quest 성능평가 ({mode})", "", f"- 실행 시각: {datetime.now():%Y-%m-%d %H:%M:%S}"]
    L += [f"- {k}: {v}" for k, v in info.items()]
    L += [f"- Training condition: {args.condition}", f"- RF n_jobs: {args.rf_jobs}", f"- mirror(좌우반전): {not args.no_mirror}", ""]
    if metric_rows:
        L += ["## 분류 성능", "", "| Camera | Model | Subset | Frames | Accuracy | Macro F1 |",
              "|---|---|---|---:|---:|---:|"]
        L += [f"| {c} | {m.upper()} | {s} | {n} | {a:.4f} | {f:.4f} |" for c, m, s, n, a, f in metric_rows]
        L += ["", "- all: 라벨 있는 전체 프레임 / pure: 30프레임 윈도우가 한 단계 안에 완전히 들어간 프레임",
              "- Macro F1: 평가 데이터에 존재하는 클래스(0~6)를 동일 가중 평균", "",
              "### 영상별 Accuracy(all)", "", "| Video | Camera | Model | Frames | Acc |", "|---|---|---|---:|---:|"]
        L += [f"| {v} | {c} | {m.upper()} | {n} | {a:.4f} |" for v, c, m, n, a in per_video]
        L += [""]
    if time_rows:
        L += ["## 처리 성능 (이 기기 기준)", ""]
        if mode == "live":
            L += ["| Model | MediaPipe ms | Model ms (mean/p95) | Processing ms | Processing FPS | End-to-end FPS |",
                  "|---|---:|---:|---:|---:|---:|"]
            L += [f"| {r[0].upper()} | {r[1]:.2f} | {r[3]:.2f} / {r[5]:.2f} | {r[6]:.2f} | {r[7]:.1f} | {r[8]:.1f} |"
                  for r in time_rows]
            L += ["", "- End-to-end FPS는 카메라 프레임레이트(보통 30)에 의해 상한이 걸림"]
        else:
            L += ["| Model | MediaPipe ms (mean/p95) | Model ms (mean/p50/p95) | Total ms | Processing FPS |",
                  "|---|---:|---:|---:|---:|"]
            L += [f"| {r[0].upper()} | {r[1]:.2f} / {r[2]:.2f} | {r[3]:.2f} / {r[4]:.2f} / {r[5]:.2f} | {r[6]:.2f} | {r[7]:.1f} |"
                  for r in time_rows]
        L += ["", "- Model ms = 특징 추출(275D) + 윈도우 구성 + 모델 추론", ""]
    txt = "\n".join(L)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fp:
        fp.write(txt)
    with open(os.path.join(out, "device.json"), "w") as fp:
        json.dump(info, fp, indent=2)
    print("\n" + txt)
    print(f"\n[저장] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["A","B"], default="A", help="A: public, B: campus")
    ap.add_argument("--dir", help="녹화 폴더 (*.mp4 + *_labels.csv)")
    ap.add_argument("--video", nargs="*", help="평가할 영상 파일(들)")
    ap.add_argument("--models", nargs="+", default=["rf", "lstm"], choices=["rf", "lstm"])
    ap.add_argument("--no-mirror", action="store_true",
                    help="좌우반전 끄기 (기본: 실시간 실행과 동일하게 원본 영상을 좌우반전 후 인식)")
    ap.add_argument("--rf-jobs", type=int, default=1, help="RF 추론 스레드 수 (실시간 단일 샘플은 1 권장)")
    ap.add_argument("--live", action="store_true", help="카메라 실시간 FPS/지연시간 벤치마크")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--show", action="store_true", help="live 모드에서 화면 표시 (표시 비용 포함)")
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "results"))
    args = ap.parse_args()

    out = os.path.join(args.out, datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + args.condition + ("_live" if args.live else ""))
    os.makedirs(out, exist_ok=True)
    if args.live:
        live(args, out)
    else:
        offline(args, out)


if __name__ == "__main__":
    main()
