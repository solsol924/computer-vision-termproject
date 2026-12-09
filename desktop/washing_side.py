"""Identify which hand is being washed from the current hand landmarks."""
from collections import deque

import numpy as np


from scoring import BILATERAL_STEPS
TIPS = [8, 12, 16, 20]
MCP = [5, 9, 13, 17]
PIP = [6, 10, 14, 18]


class WashingSideTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step = None
        self.previous = None
        self.motion = deque(maxlen=8)
        self.votes = deque(maxlen=6)
        self.missed_frames = 0

    def resolve(self, step, landmarks, scores, aspect):
        if step != self.step:
            self.reset()
            self.step = step
        if step not in BILATERAL_STEPS:
            return None
        min_score = .60 if step == 2 else .55
        if min(scores) < min_score or not all(hand.any() for hand in landmarks) or not np.isfinite(landmarks).all():
            self._missed_observation(step)
            return None

        hands = landmarks[:, :, :2] * (1.0, aspect)
        widths = np.linalg.norm(hands[:, 5] - hands[:, 17], axis=1)
        if min(widths) < .018:
            if step != 2:
                self._missed_observation(step)
            return None
        self.missed_frames = 0
        palms = hands[:, [0, 5, 9, 13, 17]].mean(axis=1)
        scale = float(widths.mean())
        candidate = None
        if step == 2:
            candidate = self._hand_back(hands, palms, scale)
        elif step == 5:
            candidate = self._thumb(hands, palms, widths, scale)
        else:
            candidate = self._fingertips(hands, palms, widths, scale)
        self.votes.append(candidate)
        if candidate is None:
            return None
        support = self.votes.count(candidate)
        if step == 2:
            if support < 4:
                return None
        elif support < 3 or support <= self.votes.count(1 - candidate):
            return None
        # The game mirrors camera input; the model's handedness labels are reversed.
        return "left" if candidate == 1 else "right"

    def _missed_observation(self, step):
        if step == 2:
            self.previous = None
            self.motion.clear()
            self.votes.clear()
        else:
            # A short occlusion need not erase the evidence from nearby frames.
            self.missed_frames += 1
            if self.missed_frames <= 2:
                self.votes.append(None)
            else:
                self.votes.clear()

    def _hand_back(self, hands, palms, scale):
        palm_points = hands[:, [0, 5, 9, 13, 17]]
        fingertip_offsets = hands[:, TIPS] - palms[:, None, :]
        if self.previous is not None:
            previous_palms, previous_tips = self.previous
            palm_delta = palm_points - previous_palms
            palm_motion = np.linalg.norm(palm_delta, axis=2).mean(axis=1)
            finger_motion = np.linalg.norm(fingertip_offsets - previous_tips, axis=2).mean(axis=1)
            activity = (palm_motion + .5 * finger_motion) / scale

            # Shared motion from the hands moving together cancels out here.
            relative_palms = np.linalg.norm(palm_delta[0].mean(axis=0) - palm_delta[1].mean(axis=0))
            relative_motion = (relative_palms + .5 * finger_motion.max()) / scale
            self.motion.append((activity, relative_motion))
        self.previous = palm_points, fingertip_offsets

        if len(self.motion) < 5 or np.linalg.norm(palms[0] - palms[1]) > scale * 2.0:
            return None

        axes = hands[:, 9] - hands[:, 0]
        alignment = np.dot(axes[0], axes[1]) / max(np.linalg.norm(axes[0]) * np.linalg.norm(axes[1]), 1e-6)
        if alignment < .15:
            return None

        activity, relative_motion = zip(*self.motion)
        average = np.mean(activity, axis=0)
        rubbing = int(np.argmax(average))
        other = 1 - rubbing
        difference = average[rubbing] - average[other]
        if (average[rubbing] < .008 or np.mean(relative_motion) < .0025
                or difference < max(.0015, .08 * average[other])):
            return None
        return other

    @staticmethod
    def _thumb(hands, palms, widths, scale):
        scores = []
        for target, other in ((0, 1), (1, 0)):
            thumb = hands[target, [2, 3, 4]]
            grip = hands[other, PIP + TIPS]
            segments = np.diff(thumb, axis=0)
            offsets = grip[:, None, :] - thumb[None, :-1, :]
            fraction = (offsets * segments).sum(axis=2) / np.maximum((segments ** 2).sum(axis=1), 1e-8)
            distance = np.linalg.norm(offsets - np.clip(fraction, 0, 1)[:, :, None] * segments, axis=2)
            nearby = np.sort(distance.min(axis=1))[:3].mean() / scale
            reach = np.linalg.norm(hands[target, 4] - palms[target]) / widths[target]
            curled = np.linalg.norm(hands[other, TIPS] - hands[other, MCP], axis=1).mean() / widths[other]
            scores.append(1.5 * reach - nearby - .45 * curled if nearby < .85 and reach > .40 else -np.inf)
        return _clear_winner(scores, .15)

    @staticmethod
    def _fingertips(hands, palms, widths, scale):
        scores = []
        for target, other in ((0, 1), (1, 0)):
            tips = hands[other, TIPS]
            distance = np.linalg.norm(tips - palms[target], axis=1)
            closest = np.argsort(distance)[:3]
            contact = distance[closest].mean() / scale
            group = tips[closest]
            span = np.linalg.norm(group - group.mean(axis=0), axis=1).max() / scale
            openness = np.linalg.norm(hands[target, TIPS] - hands[target, MCP], axis=1).mean() / widths[target]
            actor_reach = np.linalg.norm(group - hands[other, MCP][closest], axis=1).mean() / widths[other]
            scores.append(1.1 * openness - contact - .45 * span - .55 * actor_reach
                          if contact < .95 and span < .65 else -np.inf)
        return _clear_winner(scores, .15)


def _clear_winner(scores, margin):
    winner = int(np.argmax(scores))
    if not np.isfinite(scores[winner]) or scores[winner] - scores[1 - winner] < margin:
        return None
    return winner
