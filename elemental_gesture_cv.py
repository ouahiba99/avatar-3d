"""
Avatar 3D — Real-Time Elemental Hand-Gesture Classifier (OpenCV + MediaPipe)

Tracks up to two hands via webcam, computes finger curl/extension states,
handedness-corrected palm normals, inter-hand distance/velocity, and rolling
15-frame wrist kinematics (dx, dy, speed, peak speed, curvature, circularity),
then classifies all 16 Avatar-inspired bending movements with confidence and
cooldown smoothing.

Supports both MediaPipe APIs:
  - mediapipe==0.10.x (mp.solutions.hands.Hands)
  - mediapipe>=1.0    (mp.tasks.vision.HandLandmarker)

Controls:
  q / Esc  Quit
  r        Reset motion trails and particles
  0        Auto-detect all elements (default)
  1        Focus Fire
  2        Focus Water
  3        Focus Air
  4        Focus Earth

Requirements (see requirements.txt):
  mediapipe>=0.10.21  (or >=1.0 with tasks API)
  numpy>=1.26
  opencv-contrib-python>=4.8
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import urllib.request

import cv2
import mediapipe as mp
import numpy as np


# ---------------------------------------------------------------------------
# Color Palette (BGR tuples for OpenCV, exact hex tokens in comments)
# ---------------------------------------------------------------------------

def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


HEX_FIRE_CRIMSON = "#B8292F"
HEX_GOLD = "#F4A226"
HEX_WATER_BLUE = "#2B7A9B"
HEX_EARTH_MOSS = "#4E6E46"
HEX_AIR_CYAN_WHITE = "#E6F7FF"

ELEMENT_COLORS: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "Fire": {
        "primary": _hex_to_bgr(HEX_FIRE_CRIMSON),
        "secondary": _hex_to_bgr(HEX_GOLD),
        "accent": (90, 225, 255),
    },
    "Water": {
        "primary": _hex_to_bgr(HEX_WATER_BLUE),
        "secondary": (245, 232, 180),  # crisp cyan-white foam
        "accent": _hex_to_bgr(HEX_GOLD),
    },
    "Air": {
        "primary": _hex_to_bgr(HEX_GOLD),
        "secondary": _hex_to_bgr(HEX_AIR_CYAN_WHITE),
        "accent": _hex_to_bgr(HEX_WATER_BLUE),
    },
    "Earth": {
        "primary": _hex_to_bgr(HEX_EARTH_MOSS),
        "secondary": _hex_to_bgr(HEX_GOLD),
        "accent": (132, 174, 198),
    },
    "Neutral": {
        "primary": (160, 175, 190),
        "secondary": (230, 238, 245),
        "accent": _hex_to_bgr(HEX_GOLD),
    },
}

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / ".cache" / "hand_landmarker.task"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Point3:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class MotionSample:
    x: float
    y: float
    z: float
    palm_scale: float
    t: float


@dataclass(frozen=True)
class HandSnapshot:
    slot_id: int
    handedness: str
    confidence: float
    landmarks: Tuple[Point3, ...]
    landmarks_px: Tuple[Tuple[int, int], ...]
    wrist: Tuple[float, float]
    palm_center: Tuple[float, float]
    palm_scale: float
    finger_extended: Dict[str, bool]
    finger_curl: Dict[str, float]
    is_open_palm: bool
    is_fist: bool
    is_flick_pose: bool
    is_relaxed: bool
    palm_normal: Tuple[float, float, float]
    vx: float
    vy: float
    speed: float
    peak_speed: float
    z_velocity: float
    circularity: float
    circular_direction: int
    curvature: float
    horizontal_span: float
    vertical_span: float
    hold_duration: float
    trail_px: Tuple[Tuple[int, int], ...] = ()


@dataclass(frozen=True)
class InterHandState:
    count: int = 0
    distance: float = 0.0
    velocity: float = 0.0
    horizontal_separation: float = 0.0
    facing_each_other: bool = False


@dataclass(frozen=True)
class GesturePrediction:
    element: str
    move_name: str
    confidence: float
    raw_confidence: float
    timestamp: float
    focus_element: Optional[str] = None
    candidates: Tuple[Tuple[str, str, float], ...] = ()


@dataclass
class _TrackMemory:
    slot_id: int
    handedness: str
    last_wrist: Tuple[float, float]
    last_seen: float
    history: Deque[MotionSample] = field(default_factory=lambda: deque(maxlen=15))
    trail_px: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=28))
    hold_duration: float = 0.0


# ---------------------------------------------------------------------------
# Geometry & Feature Helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def _dist2(a: Point3, b: Point3) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _normalize3(x: float, y: float, z: float) -> Tuple[float, float, float]:
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-6:
        return (0.0, 0.0, -1.0)
    return (x / length, y / length, z / length)


def compute_palm_normal(
    landmarks: Sequence[Point3],
    handedness: str = "Right",
) -> Tuple[float, float, float]:
    """
    Compute a unit palm normal vector from wrist (0), index MCP (5),
    and pinky MCP (17) in mirrored image coordinates:
      +x = screen right, +y = screen down (-y = up), -z = toward camera.
    Corrected for handedness so nz < -0.4 means palm faces the camera.
    """
    wrist = landmarks[0]
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    ax, ay, az = index_mcp.x - wrist.x, index_mcp.y - wrist.y, index_mcp.z - wrist.z
    bx, by, bz = pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y, pinky_mcp.z - wrist.z

    # Cross product orientation flips between Right and Left palms.
    if handedness == "Left":
        cx = ay * bz - az * by
        cy = az * bx - ax * bz
        cz = ax * by - ay * bx
    else:
        cx = by * az - bz * ay
        cy = bz * ax - bx * az
        cz = bx * ay - by * ax
    return _normalize3(cx, cy, cz)


def compute_finger_states(
    landmarks: Sequence[Point3],
    palm_scale: float,
) -> Tuple[Dict[str, bool], Dict[str, float]]:
    """Return boolean extension flags and continuous curl [0=open, 1=curled]."""
    scale = max(palm_scale, 0.03)
    wrist = landmarks[0]

    # Finger joints: (name, mcp, pip, tip)
    specs = (
        ("index", 5, 6, 8),
        ("middle", 9, 10, 12),
        ("ring", 13, 14, 16),
        ("pinky", 17, 18, 20),
    )
    extended: Dict[str, bool] = {}
    curl: Dict[str, float] = {}

    for name, mcp_i, pip_i, tip_i in specs:
        mcp, pip, tip = landmarks[mcp_i], landmarks[pip_i], landmarks[tip_i]
        tip_reach = _dist2(wrist, tip)
        pip_reach = _dist2(wrist, pip)
        # Joint angle at PIP gives curl independent of camera rotation.
        v1x, v1y = mcp.x - pip.x, mcp.y - pip.y
        v2x, v2y = tip.x - pip.x, tip.y - pip.y
        denom = max(math.hypot(v1x, v1y) * math.hypot(v2x, v2y), 1e-6)
        cos_angle = _clamp((v1x * v2x + v1y * v2y) / denom, -1.0, 1.0)
        joint_curl = _clamp((cos_angle + 0.85) / 1.75, 0.0, 1.0)
        ratio_extended = tip_reach > pip_reach + scale * 0.12
        is_ext = ratio_extended and joint_curl < 0.58
        extended[name] = is_ext
        curl[name] = round(joint_curl, 3)

    # Thumb uses tip distance from pinky MCP vs IP joint distance from pinky MCP.
    thumb_tip_d = _dist2(landmarks[4], landmarks[17])
    thumb_ip_d = _dist2(landmarks[3], landmarks[17])
    thumb_ext = thumb_tip_d > thumb_ip_d + scale * 0.14
    extended["thumb"] = thumb_ext
    curl["thumb"] = round(_clamp(1.0 - (thumb_tip_d - thumb_ip_d) / (scale * 0.55), 0.0, 1.0), 3)
    return extended, curl


def compute_kinematics(
    history: Sequence[MotionSample],
) -> Dict[str, float]:
    """
    Compute rolling velocity, peak speed, z-velocity (palm scale growth),
    curvature, span, and circularity over the last 10–15 samples.
    """
    n = len(history)
    if n < 2:
        return {
            "vx": 0.0,
            "vy": 0.0,
            "speed": 0.0,
            "peak_speed": 0.0,
            "z_velocity": 0.0,
            "circularity": 0.0,
            "circular_direction": 1,
            "curvature": 1.0,
            "horizontal_span": 0.0,
            "vertical_span": 0.0,
        }

    # Weighted rolling velocity across recent segments (newer frames carry more weight).
    w_sum = 0.0
    vx_acc = 0.0
    vy_acc = 0.0
    vz_acc = 0.0
    peak_speed = 0.0
    path_length = 0.0

    start_peak = max(1, n - 6)
    for i in range(1, n):
        a, b = history[i - 1], history[i]
        dt = max(b.t - a.t, 1e-3)
        dx = b.x - a.x
        dy = b.y - a.y
        step = math.hypot(dx, dy)
        path_length += step
        seg_speed = step / dt
        if i >= start_peak and seg_speed > peak_speed:
            peak_speed = seg_speed

        weight = i / float(n)
        vx_acc += (dx / dt) * weight
        vy_acc += (dy / dt) * weight
        scale_ref = max(a.palm_scale, 0.03)
        vz_acc += ((b.palm_scale - a.palm_scale) / scale_ref / dt) * weight
        w_sum += weight

    vx = vx_acc / w_sum if w_sum > 0 else 0.0
    vy = vy_acc / w_sum if w_sum > 0 else 0.0
    z_velocity = vz_acc / w_sum if w_sum > 0 else 0.0
    speed = math.hypot(vx, vy)

    xs = [s.x for s in history]
    ys = [s.y for s in history]
    h_span = max(xs) - min(xs)
    v_span = max(ys) - min(ys)
    chord = math.hypot(history[-1].x - history[0].x, history[-1].y - history[0].y)
    curvature = path_length / max(chord, 0.025) if path_length > 0.04 else 1.0

    # Circularity combines angular sweep and radial consistency around centroid.
    circularity = 0.0
    circ_dir = 1
    if n >= 8:
        cx = sum(xs) / n
        cy = sum(ys) / n
        vecs = [(s.x - cx, s.y - cy) for s in history]
        radii = [math.hypot(vx_, vy_) for vx_, vy_ in vecs]
        mean_r = sum(radii) / n
        if mean_r > 0.035:
            variance = sum((r - mean_r) ** 2 for r in radii) / n
            consistency = _clamp(1.0 - math.sqrt(variance) / (mean_r * 0.85), 0.0, 1.0)
            angular_travel = 0.0
            for i in range(1, n):
                ax_, ay_ = vecs[i - 1]
                bx_, by_ = vecs[i]
                angular_travel += math.atan2(ax_ * by_ - ay_ * bx_, ax_ * bx_ + ay_ * by_)
            travel = _clamp((abs(angular_travel) - 1.1) / 2.9, 0.0, 1.0)
            radius_gate = _clamp((mean_r - 0.035) / 0.045, 0.0, 1.0)
            circularity = travel * consistency * radius_gate
            if angular_travel != 0:
                circ_dir = 1 if angular_travel > 0 else -1

    return {
        "vx": vx,
        "vy": vy,
        "speed": speed,
        "peak_speed": peak_speed,
        "z_velocity": z_velocity,
        "circularity": circularity,
        "circular_direction": circ_dir,
        "curvature": curvature,
        "horizontal_span": h_span,
        "vertical_span": v_span,
    }


# ---------------------------------------------------------------------------
# HandTracker
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Wraps MediaPipe hand tracking (supports both legacy `mp.solutions.hands`
    and MediaPipe Tasks `HandLandmarker`) and maintains rolling 15-frame motion
    history, finger states, palm normals, and inter-hand metrics.
    """

    def __init__(
        self,
        max_hands: int = 2,
        history_len: int = 15,
        trail_len: int = 28,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[Path] = None,
        headless: bool = False,
    ) -> None:
        self.max_hands = max_hands
        self.history_len = history_len
        self.trail_len = trail_len
        self.tracks: Dict[int, _TrackMemory] = {}
        self._next_slot_id = 0
        self._last_inter_dist: Optional[float] = None
        self._last_timestamp: float = 0.0
        self._backend = "none"
        self._solutions_hands = None
        self._task_landmarker = None

        if not headless:
            self._init_mediapipe(
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                model_path=model_path or DEFAULT_MODEL_PATH,
            )

    def _init_mediapipe(
        self,
        min_detection_confidence: float,
        min_tracking_confidence: float,
        model_path: Path,
    ) -> None:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._solutions_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._backend = "solutions"
            return

        # MediaPipe >= 1.0 uses the Tasks Vision HandLandmarker API.
        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading hand landmarker model to {model_path} ...")
            urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._task_landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._backend = "tasks"

    def _match_track(
        self,
        wrist: Tuple[float, float],
        handedness: str,
        claimed: set[int],
    ) -> _TrackMemory:
        best: Optional[_TrackMemory] = None
        best_score = 0.34
        for slot_id, track in self.tracks.items():
            if slot_id in claimed:
                continue
            dist = math.hypot(wrist[0] - track.last_wrist[0], wrist[1] - track.last_wrist[1])
            penalty = 0.06 if track.handedness != handedness else 0.0
            if dist + penalty < best_score:
                best_score = dist + penalty
                best = track
        if best is None:
            slot_id = self._next_slot_id
            self._next_slot_id += 1
            best = _TrackMemory(
                slot_id=slot_id,
                handedness=handedness,
                last_wrist=wrist,
                last_seen=0.0,
                history=deque(maxlen=self.history_len),
                trail_px=deque(maxlen=self.trail_len),
            )
            self.tracks[slot_id] = best
        return best

    def _build_snapshot(
        self,
        landmarks: Sequence[Point3],
        handedness: str,
        confidence: float,
        frame_w: int,
        frame_h: int,
        timestamp: float,
        claimed: set[int],
    ) -> HandSnapshot:
        wrist_pt = landmarks[0]
        wrist = (wrist_pt.x, wrist_pt.y)
        palm_ids = (0, 5, 9, 13, 17)
        palm_cx = sum(landmarks[i].x for i in palm_ids) / len(palm_ids)
        palm_cy = sum(landmarks[i].y for i in palm_ids) / len(palm_ids)
        palm_scale = max(
            _dist2(landmarks[0], landmarks[9]),
            _dist2(landmarks[5], landmarks[17]) * 0.72,
            0.03,
        )

        track = self._match_track(wrist, handedness, claimed)
        claimed.add(track.slot_id)
        dt = max(timestamp - track.last_seen, 1e-3) if track.last_seen > 0 else 1.0 / 30.0
        track.last_seen = timestamp
        track.last_wrist = wrist
        track.handedness = handedness

        sample = MotionSample(wrist_pt.x, wrist_pt.y, wrist_pt.z, palm_scale, timestamp)
        track.history.append(sample)
        px_center = (int(palm_cx * frame_w), int(palm_cy * frame_h))
        track.trail_px.append(px_center)

        kin = compute_kinematics(track.history)
        if kin["speed"] < 0.14:
            track.hold_duration += min(dt, 0.1)
        else:
            track.hold_duration = 0.0

        finger_ext, finger_curl = compute_finger_states(landmarks, palm_scale)
        non_thumb_ext = sum(1 for k in ("index", "middle", "ring", "pinky") if finger_ext[k])
        is_open = non_thumb_ext >= 3
        is_fist = non_thumb_ext <= 1 and not (finger_ext["index"] and finger_ext["middle"])
        is_flick = (
            finger_ext["index"]
            and finger_ext["middle"]
            and not finger_ext["ring"]
            and not finger_ext["pinky"]
        )
        is_relaxed = (not is_open) and (not is_fist) and (not is_flick)
        palm_normal = compute_palm_normal(landmarks, handedness)
        landmarks_px = tuple((int(p.x * frame_w), int(p.y * frame_h)) for p in landmarks)

        return HandSnapshot(
            slot_id=track.slot_id,
            handedness=handedness,
            confidence=confidence,
            landmarks=tuple(landmarks),
            landmarks_px=landmarks_px,
            wrist=wrist,
            palm_center=(palm_cx, palm_cy),
            palm_scale=palm_scale,
            finger_extended=finger_ext,
            finger_curl=finger_curl,
            is_open_palm=is_open,
            is_fist=is_fist,
            is_flick_pose=is_flick,
            is_relaxed=is_relaxed,
            palm_normal=palm_normal,
            vx=kin["vx"],
            vy=kin["vy"],
            speed=kin["speed"],
            peak_speed=kin["peak_speed"],
            z_velocity=kin["z_velocity"],
            circularity=kin["circularity"],
            circular_direction=int(kin["circular_direction"]),
            curvature=kin["curvature"],
            horizontal_span=kin["horizontal_span"],
            vertical_span=kin["vertical_span"],
            hold_duration=track.hold_duration,
            trail_px=tuple(track.trail_px),
        )

    def update_from_landmarks(
        self,
        detections: Sequence[Tuple[Sequence[Point3], str, float]],
        frame_w: int,
        frame_h: int,
        timestamp: float,
    ) -> Tuple[List[HandSnapshot], InterHandState]:
        """Update tracker state from pre-extracted normalized mirrored landmarks."""
        claimed: set[int] = set()
        snapshots: List[HandSnapshot] = []
        for lm_list, handedness, score in detections[: self.max_hands]:
            if len(lm_list) < 21:
                continue
            snapshots.append(
                self._build_snapshot(
                    lm_list, handedness, float(score), frame_w, frame_h, timestamp, claimed
                )
            )

        # Prune stale tracks after brief grace period
        stale = [sid for sid, tr in self.tracks.items() if sid not in claimed and timestamp - tr.last_seen > 0.45]
        for sid in stale:
            del self.tracks[sid]

        dt = max(timestamp - self._last_timestamp, 1e-3) if self._last_timestamp > 0 else 1.0 / 30.0
        self._last_timestamp = timestamp

        if len(snapshots) >= 2:
            a, b = snapshots[0], snapshots[1]
            dist = math.hypot(a.palm_center[0] - b.palm_center[0], a.palm_center[1] - b.palm_center[1])
            vel = (dist - self._last_inter_dist) / dt if self._last_inter_dist is not None else 0.0
            self._last_inter_dist = dist
            horiz_sep = abs(a.palm_center[0] - b.palm_center[0])
            # Facing each other: x-normals point inward toward the opposite hand.
            a_right = b.palm_center[0] > a.palm_center[0]
            facing = (a.palm_normal[0] > 0.25 and b.palm_normal[0] < -0.25) if a_right else (
                a.palm_normal[0] < -0.25 and b.palm_normal[0] > 0.25
            )
            inter = InterHandState(
                count=len(snapshots),
                distance=dist,
                velocity=vel,
                horizontal_separation=horiz_sep,
                facing_each_other=facing,
            )
        else:
            self._last_inter_dist = None
            inter = InterHandState(count=len(snapshots))

        return snapshots, inter

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> Tuple[List[HandSnapshot], InterHandState]:
        """Run MediaPipe inference on a mirrored BGR webcam frame."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections: List[Tuple[List[Point3], str, float]] = []

        if self._backend == "solutions" and self._solutions_hands is not None:
            result = self._solutions_hands.process(rgb)
            if result.multi_hand_landmarks:
                for i, lm_set in enumerate(result.multi_hand_landmarks):
                    pts = [Point3(lm.x, lm.y, lm.z) for lm in lm_set.landmark]
                    label = "Right"
                    score = 1.0
                    if result.multi_handedness and i < len(result.multi_handedness):
                        cls = result.multi_handedness[i].classification[0]
                        label = cls.label or "Right"
                        score = float(cls.score)
                    detections.append((pts, label, score))
        elif self._backend == "tasks" and self._task_landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int(timestamp * 1000), 1)
            result = self._task_landmarker.detect_for_video(mp_image, ts_ms)
            for i, lm_list in enumerate(result.hand_landmarks or []):
                pts = [Point3(lm.x, lm.y, lm.z) for lm in lm_list]
                label = "Right"
                score = 1.0
                if result.handedness and i < len(result.handedness) and result.handedness[i]:
                    cat = result.handedness[i][0]
                    label = cat.category_name or "Right"
                    score = float(cat.score)
                detections.append((pts, label, score))

        return self.update_from_landmarks(detections, w, h, timestamp)

    def reset_trails(self) -> None:
        """Clear rolling motion trails and histories without dropping detector."""
        for track in self.tracks.values():
            track.trail_px.clear()
            track.history.clear()
            track.hold_duration = 0.0
        self._last_inter_dist = None

    def close(self) -> None:
        if self._solutions_hands is not None:
            self._solutions_hands.close()
            self._solutions_hands = None
        if self._task_landmarker is not None:
            self._task_landmarker.close()
            self._task_landmarker = None


# ---------------------------------------------------------------------------
# GestureClassifier (All 16 Avatar Elemental Moves)
# ---------------------------------------------------------------------------

class GestureClassifier:
    """
    Classifies all 16 elemental bending moves across Fire, Water, Air, and Earth
    with exponential confidence smoothing, activation hysteresis, and cooldown.
    """

    def __init__(
        self,
        min_confidence: float = 0.42,
        cooldown_seconds: float = 0.38,
        smoothing_alpha: float = 0.35,
    ) -> None:
        self.min_confidence = min_confidence
        self.cooldown_seconds = cooldown_seconds
        self.smoothing_alpha = smoothing_alpha
        self.focus_element: Optional[str] = None
        self._smoothed_scores: Dict[Tuple[str, str], float] = {}
        self._active_element: str = "Neutral"
        self._active_move: str = "Ready"
        self._active_conf: float = 0.0
        self._last_switch_time: float = -10.0

    def reset(self) -> None:
        self._smoothed_scores.clear()
        self._active_element = "Neutral"
        self._active_move = "Ready"
        self._active_conf = 0.0
        self._last_switch_time = -10.0

    def set_focus_element(self, element: Optional[str]) -> None:
        self.focus_element = element if element in ("Fire", "Water", "Air", "Earth") else None

    def _score_all(
        self,
        hands: Sequence[HandSnapshot],
        inter: InterHandState,
    ) -> List[Tuple[str, str, float]]:
        out: List[Tuple[str, str, float]] = []
        if not hands:
            return out

        def add(element: str, move: str, score: float) -> None:
            if score <= 0.05:
                return
            if self.focus_element and element != self.focus_element:
                return
            out.append((element, move, _clamp(score, 0.0, 1.0)))

        # ---------------- Two-Hand Elemental Moves ----------------
        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            both_open = a.is_open_palm and b.is_open_palm
            both_up = a.palm_normal[1] < -0.38 and b.palm_normal[1] < -0.38
            both_fwd = a.palm_normal[2] < -0.38 and b.palm_normal[2] < -0.38
            avg_circ = (a.circularity + b.circularity) * 0.5
            avg_vy = (a.vy + b.vy) * 0.5
            avg_speed = (a.speed + b.speed) * 0.5

            # Water: Spiral Pull — both hands circling inward within close range
            if avg_circ >= 0.36 and inter.distance < 0.48:
                inward_bonus = 0.16 if inter.velocity < 0.15 else 0.0
                score = 0.50 + avg_circ * 0.36 + inward_bonus
                add("Water", "Spiral Pull", score)

            # Water: Wave Redirect — one hand rising smoothly while the other extends forward level
            a_rise_b_fwd = (
                a.vy < -0.18
                and abs(b.vy) < 0.25
                and b.palm_normal[2] < -0.38
                and b.is_open_palm
            )
            b_rise_a_fwd = (
                b.vy < -0.18
                and abs(a.vy) < 0.25
                and a.palm_normal[2] < -0.38
                and a.is_open_palm
            )
            if a_rise_b_fwd or b_rise_a_fwd:
                rising_vy = abs(a.vy if a_rise_b_fwd else b.vy)
                add("Water", "Wave Redirect", 0.56 + _clamp(rising_vy / 1.2, 0.0, 0.38))

            # Water: Mist Lift — both palms facing upward with slow, steady upward movement
            if both_up and -0.78 < avg_vy < -0.05 and abs(a.vy - b.vy) < 0.45:
                add("Water", "Mist Lift", 0.62 + _clamp(abs(avg_vy) / 0.5, 0.0, 0.32))

            # Air: Upward Gust Sweep — both arms sweeping upward together smoothly
            if both_open and a.vy < -0.32 and b.vy < -0.32 and avg_speed > 0.38:
                add("Air", "Upward Gust Sweep", 0.58 + _clamp(abs(avg_vy) / 1.1, 0.0, 0.36))

            # Air: Fingertip Vortex Spin — relaxed opposing hands framing a small circular motion
            if (
                (a.is_relaxed or b.is_relaxed)
                and 0.06 <= inter.distance <= 0.40
                and avg_circ >= 0.32
                and (inter.facing_each_other or inter.distance < 0.28)
            ):
                add("Air", "Fingertip Vortex Spin", 0.55 + avg_circ * 0.38)

            # Air: Evasive Arc — wide horizontal separation with fast lateral motion
            if inter.horizontal_separation > 0.46 and max(abs(a.vx), abs(b.vx)) > 0.48:
                add(
                    "Air",
                    "Evasive Arc",
                    0.54 + _clamp((inter.horizontal_separation - 0.42) * 0.8 + max(abs(a.vx), abs(b.vx)) * 0.25, 0.0, 0.42),
                )

            # Earth: Stone-Wall Push — both palms facing forward and pushing steadily outward
            if both_open and both_fwd:
                push = max(a.z_velocity, b.z_velocity, (a.z_velocity + b.z_velocity) * 0.5)
                if push > 0.22 or (abs(a.vy) < 0.25 and abs(b.vy) < 0.25 and inter.velocity > -0.15):
                    add("Earth", "Stone-Wall Push", 0.56 + _clamp(push / 1.4, 0.0, 0.38))

        # ---------------- Single-Hand Elemental Moves ----------------
        for h in hands:
            # Fire: Finger-Flick Spark — index+middle extended, ring+pinky curled, quick snap
            if h.is_flick_pose and (h.peak_speed > 0.36 or h.speed > 0.28):
                add("Fire", "Finger-Flick Spark", 0.62 + _clamp(h.peak_speed / 1.5, 0.0, 0.35))

            # Fire: Palm Thrust — open palm facing forward with rapid forward/outward velocity spike
            if h.is_open_palm and h.palm_normal[2] < -0.40 and (h.z_velocity > 0.45 or h.peak_speed > 0.95):
                burst = max(h.z_velocity * 0.65, h.peak_speed * 0.55)
                add("Fire", "Palm Thrust", 0.54 + _clamp(burst / 1.6, 0.0, 0.42))

            # Fire: Whip Arc — fast high sweeping motion along a curved trajectory
            if h.palm_center[1] < 0.52 and h.speed > 0.55 and h.curvature >= 1.18:
                add("Fire", "Whip Arc", 0.52 + _clamp(h.speed * 0.28 + (h.curvature - 1.15) * 0.32, 0.0, 0.44))

            # Fire: Sweeping Crescent — wide horizontal sweep across the frame
            if h.horizontal_span >= 0.24 and abs(h.vx) > abs(h.vy) * 1.25 and abs(h.vx) > 0.45:
                add("Fire", "Sweeping Crescent", 0.54 + _clamp(h.horizontal_span * 1.1, 0.0, 0.42))

            # Water: Whip Splash — sudden wrist snap in the lower half of the frame
            is_snap = h.horizontal_span < 0.24 or h.peak_speed > h.speed * 1.28
            if h.palm_center[1] > 0.52 and h.peak_speed > 0.72 and h.speed > 0.32 and is_snap:
                add("Water", "Whip Splash", 0.54 + _clamp(h.peak_speed / 1.8, 0.0, 0.42))

            # Air: Circular Palm Redirection — open palm tracing continuous circles
            if h.is_open_palm and h.circularity >= 0.42:
                add("Air", "Circular Palm Redirection", 0.52 + h.circularity * 0.44)

            # Earth: Grounded Fist Punch — closed fist moving rapidly downward
            if h.is_fist and h.vy > 0.55 and h.vy > abs(h.vx) * 1.1:
                add("Earth", "Grounded Fist Punch", 0.60 + _clamp((h.vy - 0.4) / 1.3, 0.0, 0.38))

            # Earth: Rock-Levitation Hold — steady upward-facing palm held > 0.5s
            if h.palm_normal[1] < -0.42 and h.speed < 0.14 and h.hold_duration >= 0.5:
                add("Earth", "Rock-Levitation Hold", 0.64 + _clamp((h.hold_duration - 0.5) * 0.25, 0.0, 0.32))

            # Earth: Downward Palm Slam — flat open hand slamming sharply downward
            if h.is_open_palm and h.vy > 0.60 and h.vy > abs(h.vx) * 1.1:
                add("Earth", "Downward Palm Slam", 0.58 + _clamp((h.vy - 0.45) / 1.3, 0.0, 0.38))

        # Deduplicate keeping highest raw score per (element, move_name)
        best_map: Dict[Tuple[str, str], float] = {}
        for elem, move, score in out:
            key = (elem, move)
            if score > best_map.get(key, 0.0):
                best_map[key] = score
        return [(k[0], k[1], v) for k, v in sorted(best_map.items(), key=lambda item: -item[1])]

    def classify(
        self,
        hands: Sequence[HandSnapshot],
        inter: InterHandState,
        timestamp: float,
    ) -> GesturePrediction:
        candidates = self._score_all(hands, inter)
        active_keys = {(e, m): s for e, m, s in candidates}

        # Exponential smoothing across every tracked candidate move
        all_keys = set(self._smoothed_scores.keys()) | set(active_keys.keys())
        for key in all_keys:
            raw = active_keys.get(key, 0.0)
            prev = self._smoothed_scores.get(key, 0.0)
            updated = prev + self.smoothing_alpha * (raw - prev)
            if updated < 0.02 and raw == 0.0:
                self._smoothed_scores.pop(key, None)
            else:
                self._smoothed_scores[key] = updated

        best_key: Optional[Tuple[str, str]] = None
        best_smooth = 0.0
        for key, score in self._smoothed_scores.items():
            if self.focus_element and key[0] != self.focus_element:
                continue
            if score > best_smooth:
                best_smooth = score
                best_key = key

        if best_key is not None and best_smooth >= self.min_confidence:
            same_move = best_key == (self._active_element, self._active_move)
            cooldown_elapsed = (timestamp - self._last_switch_time) >= self.cooldown_seconds
            # Switch immediately if significantly stronger or cooldown has elapsed.
            if same_move or cooldown_elapsed or best_smooth > self._active_conf + 0.20:
                self._active_element, self._active_move = best_key
                self._active_conf = best_smooth
                if not same_move:
                    self._last_switch_time = timestamp
            else:
                self._active_conf = self._smoothed_scores.get(
                    (self._active_element, self._active_move), self._active_conf * 0.92
                )
        else:
            if (timestamp - self._last_switch_time) >= self.cooldown_seconds * 1.6:
                self._active_element = self.focus_element or "Neutral"
                self._active_move = "Ready" if hands else "No Hand"
                self._active_conf *= 0.85

        raw_conf = active_keys.get((self._active_element, self._active_move), 0.0)
        return GesturePrediction(
            element=self._active_element,
            move_name=self._active_move,
            confidence=_clamp(self._active_conf, 0.0, 1.0),
            raw_confidence=_clamp(raw_conf, 0.0, 1.0),
            timestamp=timestamp,
            focus_element=self.focus_element,
            candidates=tuple(candidates[:4]),
        )


# ---------------------------------------------------------------------------
# HUDRenderer (Landmarks, Tapered Motion Trails, Particles, HUD Card)
# ---------------------------------------------------------------------------

class HUDRenderer:
    """Draws color-coded landmarks, trails, particles, and move HUD on BGR frames."""

    def __init__(self, max_particles: int = 160) -> None:
        self.max_particles = max_particles
        self._particles: List[Dict[str, float]] = []
        self._rng = random.Random(42)

    def reset(self) -> None:
        self._particles.clear()

    def _spawn_particles(
        self,
        hands: Sequence[HandSnapshot],
        element: str,
        palette: Dict[str, Tuple[int, int, int]],
    ) -> None:
        for h in hands:
            if not h.trail_px:
                continue
            if h.speed < 0.25 and h.circularity < 0.35:
                continue
            cx, cy = h.trail_px[-1]
            burst = 3 if h.peak_speed > 0.75 else 1
            for _ in range(burst):
                if len(self._particles) >= self.max_particles:
                    self._particles.pop(0)
                angle = self._rng.uniform(0.0, math.tau)
                spd = self._rng.uniform(25.0, 110.0)
                color = palette["primary"] if self._rng.random() < 0.55 else palette["secondary"]
                vy_bias = -55.0 if element == "Fire" else (45.0 if element == "Earth" else 0.0)
                self._particles.append({
                    "x": float(cx) + self._rng.uniform(-8.0, 8.0),
                    "y": float(cy) + self._rng.uniform(-8.0, 8.0),
                    "vx": math.cos(angle) * spd + h.vx * 55.0,
                    "vy": math.sin(angle) * spd + h.vy * 55.0 + vy_bias,
                    "life": self._rng.uniform(0.32, 0.72),
                    "max_life": 0.72,
                    "size": self._rng.uniform(2.5, 6.5),
                    "b": float(color[0]),
                    "g": float(color[1]),
                    "r": float(color[2]),
                })

    def _update_and_draw_particles(self, canvas: np.ndarray, dt: float) -> None:
        alive: List[Dict[str, float]] = []
        for p in self._particles:
            p["life"] -= dt
            if p["life"] <= 0.0:
                continue
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vx"] *= math.pow(0.92, dt * 60.0)
            p["vy"] *= math.pow(0.92, dt * 60.0)
            t = _clamp(p["life"] / p["max_life"], 0.0, 1.0)
            radius = max(1, int(p["size"] * t))
            col = (int(p["b"] * t), int(p["g"] * t), int(p["r"] * t))
            cv2.circle(canvas, (int(p["x"]), int(p["y"])), radius, col, -1, lineType=cv2.LINE_AA)
            alive.append(p)
        self._particles = alive

    def _draw_trails(
        self,
        canvas: np.ndarray,
        hands: Sequence[HandSnapshot],
        palette: Dict[str, Tuple[int, int, int]],
    ) -> None:
        overlay = canvas.copy()
        for h in hands:
            pts = h.trail_px
            if len(pts) < 2:
                continue
            n = len(pts)
            for i in range(1, n):
                u = i / float(n - 1)
                thickness = max(1, int(2 + 10 * u))
                # Blend secondary -> primary along the trail for rich elemental flow.
                b = int(palette["primary"][0] * (1 - u) + palette["secondary"][0] * u)
                g = int(palette["primary"][1] * (1 - u) + palette["secondary"][1] * u)
                r = int(palette["primary"][2] * (1 - u) + palette["secondary"][2] * u)
                cv2.line(overlay, pts[i - 1], pts[i], (b, g, r), thickness, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.52, canvas, 0.48, 0.0, canvas)

    def _draw_landmarks(
        self,
        canvas: np.ndarray,
        hands: Sequence[HandSnapshot],
        palette: Dict[str, Tuple[int, int, int]],
    ) -> None:
        for h in hands:
            px = h.landmarks_px
            if len(px) < 21:
                continue
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, px[a], px[b], palette["primary"], 2, lineType=cv2.LINE_AA)
            for i, pt in enumerate(px):
                col = palette["secondary"] if i in (4, 8, 12, 16, 20) else (240, 245, 250)
                r = 5 if i in (4, 8, 12, 16, 20) else 3
                cv2.circle(canvas, pt, r, col, -1, lineType=cv2.LINE_AA)

            # Palm normal direction arrow originating at palm center
            cx, cy = int(h.palm_center[0] * canvas.shape[1]), int(h.palm_center[1] * canvas.shape[0])
            nx, ny, nz = h.palm_normal
            tip = (int(cx + nx * 56), int(cy + ny * 56))
            arrow_col = palette["accent"] if nz < -0.35 else palette["secondary"]
            cv2.arrowedLine(canvas, (cx, cy), tip, arrow_col, 2, tipLength=0.28, line_type=cv2.LINE_AA)

    def render(
        self,
        frame_bgr: np.ndarray,
        hands: Sequence[HandSnapshot],
        inter: InterHandState,
        prediction: GesturePrediction,
        dt: float = 1.0 / 30.0,
    ) -> np.ndarray:
        """Return an annotated BGR frame with trails, particles, landmarks, and HUD."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        palette = ELEMENT_COLORS.get(prediction.element, ELEMENT_COLORS["Neutral"])

        self._draw_trails(canvas, hands, palette)
        self._spawn_particles(hands, prediction.element, palette)
        self._update_and_draw_particles(canvas, max(0.001, min(dt, 0.05)))
        self._draw_landmarks(canvas, hands, palette)

        # Translucent HUD panel (top-left)
        panel_w = min(410, w - 28)
        panel_h = 138
        panel = canvas.copy()
        cv2.rectangle(panel, (14, 14), (14 + panel_w, 14 + panel_h), (16, 22, 28), -1)
        cv2.addWeighted(panel, 0.72, canvas, 0.28, 0.0, canvas)
        cv2.rectangle(canvas, (14, 14), (14 + panel_w, 14 + panel_h), palette["primary"], 2)

        # Active element badge
        cv2.rectangle(canvas, (26, 26), (128, 54), palette["primary"], -1)
        cv2.putText(
            canvas,
            prediction.element.upper(),
            (36, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Mode pill (Auto vs Focus)
        mode_text = f"FOCUS: {prediction.focus_element.upper()}" if prediction.focus_element else "AUTO DETECT"
        cv2.putText(
            canvas,
            mode_text,
            (142, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (200, 215, 228),
            1,
            cv2.LINE_AA,
        )

        # Move name
        cv2.putText(
            canvas,
            prediction.move_name,
            (26, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            palette["secondary"],
            2,
            cv2.LINE_AA,
        )

        # Confidence bar
        bar_x, bar_y, bar_w, bar_h = 26, 98, panel_w - 28, 10
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (42, 54, 66), -1)
        fill_w = int(bar_w * _clamp(prediction.confidence, 0.0, 1.0))
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), palette["primary"], -1)

        # Compact live telemetry row
        lead_speed = max((hand.speed for hand in hands), default=0.0)
        lead_circ = max((hand.circularity for hand in hands), default=0.0)
        stats = (
            f"HANDS {len(hands)}/2   DIST {inter.distance:.2f}   "
            f"SPD {lead_speed:.2f}   CIRC {lead_circ:.2f}   CONF {int(prediction.confidence * 100)}%"
        )
        cv2.putText(
            canvas,
            stats,
            (26, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (215, 226, 236),
            1,
            cv2.LINE_AA,
        )

        # Bottom hotkey bar
        footer = "Q Quit  |  R Reset Trails  |  0 Auto  |  1 Fire  |  2 Water  |  3 Air  |  4 Earth"
        cv2.putText(
            canvas,
            footer,
            (18, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )
        return canvas


# ---------------------------------------------------------------------------
# Live Webcam Runner
# ---------------------------------------------------------------------------

def run_webcam(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    initial_element: Optional[str] = None,
    model_path: Optional[Path] = None,
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    tracker = HandTracker(model_path=model_path)
    classifier = GestureClassifier()
    classifier.set_focus_element(initial_element)
    renderer = HUDRenderer()

    prev_time = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # Mirror for natural selfie interaction.
            now = time.monotonic()
            dt = max(1e-3, min(now - prev_time, 0.08))
            prev_time = now

            hands, inter = tracker.process(frame, now)
            prediction = classifier.classify(hands, inter, now)
            output = renderer.render(frame, hands, inter, prediction, dt)
            cv2.imshow("Avatar 3D — Elemental Gesture Classifier", output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                tracker.reset_trails()
                classifier.reset()
                renderer.reset()
            elif key == ord("0"):
                classifier.set_focus_element(None)
            elif key == ord("1"):
                classifier.set_focus_element("Fire")
            elif key == ord("2"):
                classifier.set_focus_element("Water")
            elif key == ord("3"):
                classifier.set_focus_element("Air")
            elif key == ord("4"):
                classifier.set_focus_element("Earth")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avatar-inspired elemental hand gesture tracker.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    parser.add_argument("--width", type=int, default=1280, help="Capture width.")
    parser.add_argument("--height", type=int, default=720, help="Capture height.")
    parser.add_argument(
        "--element",
        choices=("Fire", "Water", "Air", "Earth"),
        default=None,
        help="Optional single-element focus filter.",
    )
    parser.add_argument("--model", type=Path, default=None, help="Path to hand_landmarker.task (MediaPipe >= 1.0).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_webcam(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        initial_element=args.element,
        model_path=args.model,
    )
