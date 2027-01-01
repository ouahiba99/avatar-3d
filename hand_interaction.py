"""Debounced hand-pose measurements and pinch-charge/cast state."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InteractionSample:
    pinch_ratio: float = 1.0
    charge: float = 0.0
    pinching: bool = False
    fist: bool = False
    open_palm: bool = False
    gesture: str = "RELAXED"
    confidence: float = 0.0
    cast_event: bool = False
    cast_strength: float = 0.0


class _HandInteraction:
    def __init__(self):
        self.pinching = False
        self.pinch_timer = 0.0
        self.charge = 0.0
        self.fist = False
        self.open_palm = False
        self.pose_timer = 0.0
        self.sample = InteractionSample()


class HandInteractionController:
    """Normalize thumb/index distance and stabilize simple hand poses."""

    PINCH_ENTER = 0.30
    PINCH_EXIT = 0.47
    POSE_DEBOUNCE = 0.055
    MIN_CONFIDENCE = 0.35

    def __init__(self):
        self.hands = {}

    @staticmethod
    def _distance(landmarks, a, b):
        pa, pb = landmarks[a], landmarks[b]
        return math.hypot(pa.x - pb.x, pa.y - pb.y)

    def update(self, hand_id, landmarks, dt, confidence=1.0):
        dt = min(max(dt, 1e-4), 0.1)
        state = self.hands.setdefault(hand_id, _HandInteraction())
        confidence = min(max(float(confidence), 0.0), 1.0)
        if confidence < self.MIN_CONFIDENCE:
            old = state.sample
            state.sample = InteractionSample(
                old.pinch_ratio, state.charge, state.pinching, state.fist,
                state.open_palm, old.gesture, confidence, False, 0.0)
            return state.sample

        palm_scale = max(self._distance(landmarks, 0, 9),
                         self._distance(landmarks, 5, 17) * 0.72, 1e-4)
        finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        extended = 0
        other_extended = 0
        for idx, (tip, pip) in enumerate(finger_pairs):
            tip_reach = self._distance(landmarks, 0, tip)
            pip_reach = self._distance(landmarks, 0, pip)
            if tip_reach > pip_reach + palm_scale * 0.10:
                extended += 1
                if idx >= 1:
                    other_extended += 1

        # A closed fist curls the thumb against the index finger, which would
        # otherwise mimic a pinch ratio < 0.30. Require at least one non-index
        # finger to stay extended so closing the hand registers as FIST.
        fist_raw = extended <= 1
        pinch_ratio = self._distance(landmarks, 4, 8) / palm_scale
        was_pinching = state.pinching
        pinch_threshold = self.PINCH_EXIT if state.pinching else self.PINCH_ENTER
        pinch_candidate = (pinch_ratio < pinch_threshold) and (not fist_raw) and other_extended >= 1
        if pinch_candidate != state.pinching:
            state.pinch_timer += dt
            if state.pinch_timer >= self.POSE_DEBOUNCE:
                state.pinching = pinch_candidate
                state.pinch_timer = 0.0
        else:
            state.pinch_timer = 0.0

        fist_candidate = fist_raw and not state.pinching
        open_candidate = extended >= 3 and not state.pinching
        if fist_candidate != state.fist or open_candidate != state.open_palm:
            state.pose_timer += dt
            if state.pose_timer >= self.POSE_DEBOUNCE:
                state.fist = fist_candidate
                state.open_palm = open_candidate
                state.pose_timer = 0.0
        else:
            state.pose_timer = 0.0

        if state.pinching:
            state.charge = min(1.0, state.charge + dt * 1.15)
        else:
            # Drain charge quickly on a closed fist so effects contract cleanly.
            state.charge *= math.exp(-dt * (4.5 if state.fist else 2.5))
        released = (
            was_pinching and not state.pinching
            and not fist_raw and state.charge >= 0.08
        )
        gesture = ("PINCH" if state.pinching else "FIST" if state.fist
                   else "OPEN PALM" if state.open_palm else "RELAXED")
        state.sample = InteractionSample(
            pinch_ratio, state.charge, state.pinching, state.fist,
            state.open_palm, gesture, confidence, released,
            state.charge if released else 0.0)
        return state.sample

    def forget(self, hand_id):
        self.hands.pop(hand_id, None)

    def reset(self):
        self.hands.clear()
