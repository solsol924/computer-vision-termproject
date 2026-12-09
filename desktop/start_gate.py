"""Detect the two open palms that start a round."""
import numpy as np


FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
HOLD_SECONDS = 3.0
START_SECONDS = 0.45
MAX_FRAME_GAP = 0.3
TRACKING_GRACE_SECONDS = 2.0


def palm_status(hand, handedness_score, side, aspect):
    if not np.isfinite(hand).all() or not hand.any():
        return "missing"
    xy = hand[:, :2]
    if np.any(xy < 0.012) or np.any(xy > 0.988):
        return "frame"

    points = hand * (1.0, aspect, 1.0)
    wrist, index, middle, pinky = points[[0, 5, 9, 17]]
    width = np.linalg.norm(index - pinky)
    if width < 0.045 or handedness_score < 0.65:
        return "unclear"

    normal = np.cross(index - wrist, pinky - wrist)
    # The image's y points down. A facing palm has positive z for the Left label.
    facing_camera = normal[2] if side == 0 else -normal[2]
    if facing_camera < 0.55 * max(np.linalg.norm(normal), 1e-6):
        return "face"

    palm_axis = middle - wrist
    palm_axis /= max(np.linalg.norm(palm_axis), 1e-6)
    for mcp, pip, tip in FINGERS:
        lower = points[pip] - points[mcp]
        upper = points[tip] - points[pip]
        if (np.dot(lower, upper) < 0.48 * np.linalg.norm(lower) * np.linalg.norm(upper)
                or np.dot(points[tip] - points[mcp], palm_axis) < 0.36 * width):
            return "spread"
    thumb = points[4] - points[2]
    if np.linalg.norm(thumb) < 0.27 * width or np.linalg.norm(points[4] - index) < 0.43 * width:
        return "spread"
    return "ready"


class StartGate:
    def __init__(self):
        self.reset()

    def reset(self):
        self.since = None
        self.last_ready = None
        self.start_shown_at = None

    def update(self, ready, now):
        recent = self.last_ready is not None and now - self.last_ready <= TRACKING_GRACE_SECONDS
        if self.start_shown_at is not None:
            if now - self.start_shown_at < START_SECONDS:
                return 1.0, "START!", False, not ready and recent
            return 1.0, None, True, False

        if not recent:
            self.reset()

        if ready:
            if self.since is None:
                self.since = now
            self.last_ready = now
        elif self.since is None:
            return 0.0, None, False, False

        grace = not ready
        held = now - self.since
        if held < HOLD_SECONDS:
            return held / HOLD_SECONDS, None, False, grace
        self.start_shown_at = now
        return 1.0, "START!", False, grace
