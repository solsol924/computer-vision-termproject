"""
뽀득퀘스트 - 손 씻기 단계 판단 + 점수 계산

분류 모델이 매 프레임 내놓는 (예측 단계, 신뢰도)를 받아
  1) 최근 N프레임 다수결로 '안정된 단계'를 정하고
  2) 조건을 만족하는 동안만 단계별 시간을 누적하고
  3) 세션이 끝나면 단계별 점수와 총점을 계산한다.

단계 번호는 WHO 순서 (분류기 라벨과 반드시 맞출 것)
  0 = 기타(정지·전환·수도꼭지 등)
  1 = 손바닥 비비기          2 = 손등 문지르기
  3 = 손깍지 끼고 비비기      4 = 손가락 마주 잡고 문지르기
  5 = 엄지 돌려 문지르기      6 = 손톱 밑 문지르기

점수 (단계마다 100점, 총점 = 6단계 평균)
  시간 점수 70점 : min(누적시간 / 목표시간, 1) × 70
  정확도 점수 30점: 누적된 프레임의 평균 신뢰도를 0.6→0점, 0.95→30점으로 선형 변환
                   (시간을 하나도 못 채운 단계는 0점)
  판정: 누적 비율 < 30% → '빠뜨림', 30~99% → '부족', 100% → '완료'
  등급: 90↑ ★★★ / 70↑ ★★ / 40↑ ★ / 그 외 ☆
"""
from collections import Counter, deque

STEP_NAMES = {
    1: "손바닥 비비기",
    2: "손등 문지르기",
    3: "손깍지 끼고 비비기",
    4: "손가락 마주 잡고 문지르기",
    5: "엄지 돌려 문지르기",
    6: "손톱 밑 문지르기",
}
NUM_STEPS = 6


class HandwashSession:
    def __init__(
        self,
        target_sec=5.0,      # 단계별 목표 시간 (6단계 × 5초 = 30초)
        conf_th=0.6,         # 이 신뢰도 이상일 때만 시간 누적
        window=10,           # 다수결 창 크기 (프레임)
        stable_ratio=0.6,    # 창 안에서 이 비율 이상 같은 단계여야 '안정'
        start_sec=0.5,       # 손이 이만큼 연속 보이면 세션 시작
        end_sec=3.0,         # 손이 이만큼 연속 안 보이면 세션 종료
        max_sec=90.0,        # 세션 최대 길이
        result_hold_sec=10.0 # 결과 화면 유지 후 대기 상태로 복귀
    ):
        self.target_sec = target_sec
        self.conf_th = conf_th
        self.window = window
        self.stable_ratio = stable_ratio
        self.start_sec = start_sec
        self.end_sec = end_sec
        self.max_sec = max_sec
        self.result_hold_sec = result_hold_sec
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        self.phase = "idle"            # idle → washing → finished
        self.elapsed = 0.0
        self.seen_sec = 0.0            # idle에서 손이 연속으로 보인 시간
        self.lost_sec = 0.0            # washing에서 손이 연속으로 안 보인 시간
        self.finished_sec = 0.0
        self.step_time = [0.0] * (NUM_STEPS + 1)
        self.conf_sum = [0.0] * (NUM_STEPS + 1)
        self.conf_cnt = [0] * (NUM_STEPS + 1)
        self.first_done_order = []     # 단계를 처음 채우기 시작한 순서
        self.history = deque(maxlen=self.window)
        self.cur_step = 0
        self.cur_conf = 0.0
        self.counting = False
        self.tracking = False
        self._result = None

    # ------------------------------------------------------------------ #
    def update(self, pred, conf, tracking, motion_ok=True, dt=1 / 30):
        """
        pred      : 분류기 예측 (0~6), 손이 없으면 아무 값이나 넣고 tracking=False
        conf      : 예측 신뢰도 (0~1)
        tracking  : 양손이 안정적으로 검출됐는지 (MediaPipe valid 기반)
        motion_ok : 양손의 상대 움직임이 있는지 (가만히 대고만 있으면 False)
        dt        : 이전 프레임과의 시간 간격(초)
        return    : 게임으로 보낼 상태 dict
        """
        self.tracking = bool(tracking)

        if self.phase == "idle":
            self.seen_sec = self.seen_sec + dt if tracking else 0.0
            if self.seen_sec >= self.start_sec:
                self.phase = "washing"
            return self.state()

        if self.phase == "finished":
            self.finished_sec += dt
            if self.finished_sec >= self.result_hold_sec:
                self.reset()
            return self.state()

        # ---- washing ----
        self.elapsed += dt
        if tracking:
            self.lost_sec = 0.0
            self.history.append(int(pred))
        else:
            self.lost_sec += dt         # 가려진 프레임은 누적하지 않음 (판단 보류)
            if self.lost_sec >= 0.5:    # 0.5초 넘게 가려지면 다수결 기록도 초기화
                self.history.clear()

        self.cur_step, ratio = self._stable_step()
        self.cur_conf = float(conf) if tracking else 0.0
        # 다수결로 안정된 단계면 시간 누적 (한두 프레임 오분류는 무시).
        # 단, 이번 프레임이 그 단계로 예측됐다면 신뢰도도 기준 이상이어야 함.
        agrees = int(pred) == self.cur_step
        self.counting = (
            tracking
            and 1 <= self.cur_step <= NUM_STEPS
            and ratio >= self.stable_ratio
            and (not agrees or conf >= self.conf_th)
            and motion_ok
        )
        if self.counting:
            s = self.cur_step
            if self.step_time[s] == 0.0:
                self.first_done_order.append(s)
            self.step_time[s] += dt
            if agrees:                  # 정확도 점수는 일치한 프레임의 신뢰도로 계산
                self.conf_sum[s] += conf
                self.conf_cnt[s] += 1

        if self.lost_sec >= self.end_sec or self.elapsed >= self.max_sec:
            self.finish()
        return self.state()

    def finish(self):
        self.phase = "finished"
        self.finished_sec = 0.0
        self._result = self._compute_result()

    # ------------------------------------------------------------------ #
    def _stable_step(self):
        if not self.history:
            return 0, 0.0
        step, cnt = Counter(self.history).most_common(1)[0]
        return step, cnt / len(self.history)

    def progress(self):
        return [min(self.step_time[s] / self.target_sec, 1.0) for s in range(1, NUM_STEPS + 1)]

    def _step_score(self, s):
        ratio = min(self.step_time[s] / self.target_sec, 1.0)
        time_pts = ratio * 70
        if self.conf_cnt[s] == 0:
            acc_pts = 0.0
        else:
            mean_conf = self.conf_sum[s] / self.conf_cnt[s]
            acc_pts = max(0.0, min((mean_conf - 0.6) / 0.35, 1.0)) * 30 * ratio
        return round(time_pts + acc_pts)

    def _compute_result(self):
        steps = []
        for s in range(1, NUM_STEPS + 1):
            ratio = min(self.step_time[s] / self.target_sec, 1.0)
            status = "missing" if ratio < 0.3 else ("short" if ratio < 1.0 else "done")
            steps.append({
                "step": s,
                "name": STEP_NAMES[s],
                "sec": round(self.step_time[s], 1),
                "ratio": round(ratio, 2),
                "score": self._step_score(s),
                "status": status,
            })
        total = round(sum(x["score"] for x in steps) / NUM_STEPS)
        stars = 3 if total >= 90 else 2 if total >= 70 else 1 if total >= 40 else 0
        return {
            "type": "result",
            "total": total,
            "stars": stars,
            "steps": steps,
            "missing": [x["step"] for x in steps if x["status"] == "missing"],
            "short": [x["step"] for x in steps if x["status"] == "short"],
            "order": self.first_done_order,
            "duration": round(self.elapsed, 1),
        }

    # ------------------------------------------------------------------ #
    def state(self):
        msg = {
            "type": "state",
            "phase": self.phase,
            "step": self.cur_step if self.phase == "washing" else 0,
            "conf": round(self.cur_conf, 2),
            "counting": self.counting if self.phase == "washing" else False,
            "tracking": self.tracking,
            "progress": [round(p, 3) for p in self.progress()],
            "elapsed": round(self.elapsed, 1),
            "target_sec": self.target_sec,
        }
        if self.phase == "finished":
            msg["result"] = self._result
        return msg


BILATERAL_STEPS = (2, 5, 6)
LSTM_TRANSITION_GRACE_SECONDS = 3.0


class GuidedSession:
    """
    순서대로 진행하는 손 씻기 (game4.html용)

    규칙
      - 1→6 순서. 오른쪽 화면에 '지금 해야 할 단계'(required_step) 하나만 보여준다.
      - 현재 단계의 동작이 신뢰도 기준을 통과하면 시간이 쌓인다.
      - 2·5·6단계는 같은 게이지를 사용해 중간에 반대쪽 손을 안내한다.
      - 단계별 목표 시간을 채우면 다음 단계로 넘어간다.
      - 6단계를 모두 끝내면 성공, time_limit(120초) 안에 못 끝내거나 손을 lost_fail_sec 동안 빼면 실패.

    점수
      성공: 제한 시간과 단계별 목표 시간의 합을 기준으로 70~100점
      실패: 끝낸 단계 수 / 6 × 60
      별:   성공 90↑ ★★★ / 80↑ ★★ / 그 외 ★,  실패 ☆
    """

    def __init__(self, min_sec=10.0, max_sec=15.0, time_limit=120.0, conf_th=0.6,
                 start_sec=0.5, lost_fail_sec=5.0,
                 result_hold_sec=12.0, tracking_grace_sec=0.0, side_min_sec=None):
        self.min_sec, self.max_sec, self.time_limit = min_sec, max_sec, time_limit
        self.conf_th = conf_th
        self.start_sec, self.lost_fail_sec, self.result_hold_sec = start_sec, lost_fail_sec, result_hold_sec
        self.tracking_grace_sec = tracking_grace_sec
        self.side_min_sec = side_min_sec
        self.reset()

    def reset(self):
        self.phase = "idle"
        self.elapsed = 0.0
        self.seen_sec = 0.0
        self.lost_sec = 0.0
        self.finished_sec = 0.0
        self.required = 1                      # 지금 해야 할 단계
        self.step_time = [0.0] * (NUM_STEPS + 1)
        self.step_started = [None] * (NUM_STEPS + 1)   # 그 단계 차례가 된 시각
        self.step_done_at = [None] * (NUM_STEPS + 1)   # 그 단계를 끝낸 시각
        self.cur_step = 0
        self.counting = False
        self.tracking = False
        self.has_tracked = False
        self.step_grace_left = 0.0
        self._result = None

    def start(self):
        if self.phase == "idle":
            self.phase = "washing"
            self.step_started[1] = 0.0

    def update(self, pred, conf, tracking, dt=1 / 30, frame_gap=None, *, step_confidence=None):
        if self.phase == "idle":
            self.tracking = bool(tracking)
            self.seen_sec = self.seen_sec + dt if tracking else 0.0
            if self.seen_sec >= self.start_sec:
                self.start()
            return self.state()

        if self.phase == "finished":
            self.finished_sec += dt
            if self.finished_sec >= self.result_hold_sec:
                self.reset()
            return self.state()

        # ---- washing ----
        frame_gap = dt if frame_gap is None else frame_gap
        self.elapsed += dt
        if tracking:
            self.has_tracked = True
            self.lost_sec = 0.0
        else:
            self.lost_sec += frame_gap
        self.tracking = bool(tracking) or (
            self.has_tracked and self.lost_sec < self.tracking_grace_sec
        )

        r = self.required
        if step_confidence is not None:
            # Class 0 is the transition classification, even if another class
            # still has some probability in the model's current window.
            if pred == 0:
                count_dt = min(dt, self.step_grace_left)
                self.step_grace_left = max(0.0, self.step_grace_left - frame_gap)
                self.counting = self.step_grace_left > 1e-9
            else:
                self.counting = bool(step_confidence >= self.conf_th)
                self.step_grace_left = LSTM_TRANSITION_GRACE_SECONDS if self.counting else 0.0
                count_dt = dt if self.counting else 0.0
            self.cur_step = r if self.counting else 0
        else:
            observed = int(pred) if tracking and conf >= self.conf_th else 0
            self.cur_step = observed
            if observed == r:
                self.step_grace_left = self.tracking_grace_sec
                self.counting = True
                count_dt = dt
            elif observed == 0 and self.step_grace_left > 0:
                count_dt = min(dt, self.step_grace_left)
                self.step_grace_left = max(0.0, self.step_grace_left - frame_gap)
                self.counting = self.step_grace_left > 0
                if self.counting:
                    self.cur_step = r
            else:
                self.step_grace_left = 0.0
                self.counting = False
                count_dt = 0.0

        goal = self._goal(r)
        self.step_time[r] = min(self.step_time[r] + count_dt, goal)
        if self.step_time[r] >= goal - 1e-9:
            self.step_time[r] = goal
            self.step_done_at[r] = self.elapsed
            if r == NUM_STEPS:
                return self._finish(True, "done")
            self.required = r + 1
            self.cur_step = 0
            self.step_grace_left = 0.0
            self.counting = False
            self.step_started[self.required] = self.elapsed

        if self.elapsed >= self.time_limit:
            return self._finish(False, "time")
        if self.lost_sec >= self.lost_fail_sec:
            return self._finish(False, "left")
        return self.state()

    def _is_bilateral(self, step):
        return self.side_min_sec is not None and step in BILATERAL_STEPS

    def _goal(self, step):
        return 2 * self.side_min_sec if self._is_bilateral(step) else self.min_sec

    def _cleared_germs(self):
        germs = []
        for step in range(1, NUM_STEPS + 1):
            done = self.step_done_at[step] is not None
            if self._is_bilateral(step):
                if self.step_time[step] >= self.side_min_sec - 1e-9:
                    germs.append(f"{step}-left")
                if done:
                    germs.append(f"{step}-right")
            elif done:
                germs.append(str(step))
        return germs

    def _finish(self, success, reason):
        self.phase = "finished"
        self.finished_sec = 0.0
        steps = []
        for s in range(1, NUM_STEPS + 1):
            done = self.step_done_at[s] is not None
            took = None
            if done and self.step_started[s] is not None:
                took = round(self.step_done_at[s] - self.step_started[s], 1)
            steps.append({
                "step": s, "name": STEP_NAMES[s],
                "sec": round(self.step_time[s], 1),
                "ratio": round(min(self.step_time[s] / self._goal(s), 1.0), 2),
                "took": took,                  # 그 단계 차례가 된 뒤 끝내기까지 걸린 시간
                "status": "done" if done else ("short" if self.step_time[s] > 0 else "missing"),
            })
        n_done = sum(x["status"] == "done" for x in steps)
        if success:
            span = max(self.time_limit - sum(self._goal(s) for s in range(1, NUM_STEPS + 1)), 1e-6)
            bonus = max(0.0, min((self.time_limit - self.elapsed) / span, 1.0))
            total = round(70 + 30 * bonus)
            stars = 3 if total >= 90 else 2 if total >= 80 else 1
        else:
            total = round(n_done / NUM_STEPS * 60)
            stars = 0
        for x in steps:
            x["score"] = 100 if x["status"] == "done" else round(x["ratio"] * 100)
        self._result = {
            "type": "result", "success": success, "reason": reason,
            "total": total, "stars": stars, "steps": steps, "done_count": n_done,
            "missing": [x["step"] for x in steps if x["status"] != "done"],
            "short": [x["step"] for x in steps if x["status"] == "short"],
            "duration": round(self.elapsed, 1), "time_limit": self.time_limit, "germs_done": self._cleared_germs(),
        }
        return self.state()

    def state(self):
        goal = self._goal(self.required)
        seconds = self.step_time[self.required]
        sides = None
        if self._is_bilateral(self.required):
            sides = {"left": min(seconds, self.side_min_sec), "right": max(0.0, seconds - self.side_min_sec)}
        msg = {
            "type": "state", "mode": "guided", "phase": self.phase,
            "step": self.cur_step if self.phase == "washing" else 0,
            "required_step": self.required if self.phase == "washing" else 0,
            "step_time": round(seconds, 2) if self.phase == "washing" else 0,
            "step_goal": goal,
            "side_times": {side: round(value, 2) for side, value in sides.items()} if sides is not None else None,
            "side_goal": self.side_min_sec if sides is not None else None,
            "germs_done": self._cleared_germs(),
            "counting": self.counting if self.phase == "washing" else False,
            "tracking": self.tracking,
            "done": [self.step_done_at[s] is not None for s in range(1, NUM_STEPS + 1)],
            "progress": [round(min(self.step_time[s] / self._goal(s), 1.0), 3) for s in range(1, NUM_STEPS + 1)],
            "elapsed": round(self.elapsed, 1),
            "time_left": round(max(self.time_limit - self.elapsed, 0.0), 1),
            "time_limit": self.time_limit, "min_sec": self.min_sec, "max_sec": self.max_sec,
        }
        if self.phase == "finished":
            msg["result"] = self._result
        return msg
