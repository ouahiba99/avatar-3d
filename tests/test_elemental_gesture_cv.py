"""Deterministic tests for elemental_gesture_cv.py (all 16 bending moves)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from elemental_gesture_cv import (  # noqa: E402
    ELEMENT_COLORS,
    GestureClassifier,
    HandSnapshot,
    HandTracker,
    HUDRenderer,
    InterHandState,
    Point3,
    compute_finger_states,
    compute_palm_normal,
)


def make_hand_landmarks(
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 0.14,
    handedness: str = "Right",
    pose: str = "open",
    orientation: str = "forward",
) -> list[Point3]:
    """Build synthetic 21 MediaPipe landmarks with accurate geometry."""
    pts = [Point3(0.0, 0.0, 0.0) for _ in range(21)]
    side_sign = -1.0 if handedness == "Right" else 1.0  # thumb/index side

    # Base palm frame in local space:
    # forward: fingers up (-y), palm faces camera (-z)
    # up: fingers forward (-z), palm faces up (-y)
    # down: fingers forward (-z), palm faces down (+y)
    if orientation == "forward":
        wrist = (0.0, 0.0, 0.0)
        index_mcp = (0.35 * side_sign, -0.75, 0.0)
        middle_mcp = (0.08 * side_sign, -0.82, 0.0)
        ring_mcp = (-0.16 * side_sign, -0.76, 0.0)
        pinky_mcp = (-0.38 * side_sign, -0.66, 0.0)
        finger_dir = (0.0, -1.0, 0.0)
        curl_offset = (0.0, 0.45, -0.25)
    elif orientation == "up":
        wrist = (0.0, 0.0, 0.0)
        index_mcp = (-0.35 * side_sign, 0.0, -0.75)
        middle_mcp = (-0.08 * side_sign, 0.0, -0.82)
        ring_mcp = (0.16 * side_sign, 0.0, -0.76)
        pinky_mcp = (0.38 * side_sign, 0.0, -0.66)
        finger_dir = (0.0, 0.0, -1.0)
        curl_offset = (0.0, -0.25, 0.45)
    else:  # down
        wrist = (0.0, 0.0, 0.0)
        index_mcp = (0.35 * side_sign, 0.0, -0.75)
        middle_mcp = (0.08 * side_sign, 0.0, -0.82)
        ring_mcp = (-0.16 * side_sign, 0.0, -0.76)
        pinky_mcp = (-0.38 * side_sign, 0.0, -0.66)
        finger_dir = (0.0, 0.0, -1.0)
        curl_offset = (0.0, 0.25, 0.45)

    pts[0] = Point3(*wrist)
    pts[5] = Point3(*index_mcp)
    pts[9] = Point3(*middle_mcp)
    pts[13] = Point3(*ring_mcp)
    pts[17] = Point3(*pinky_mcp)

    # Thumb
    pts[1] = Point3(0.28 * side_sign, -0.22 if orientation == "forward" else 0.0, -0.1)
    pts[2] = Point3(0.48 * side_sign, -0.40 if orientation == "forward" else 0.0, -0.2)
    pts[3] = Point3(0.60 * side_sign, -0.56 if orientation == "forward" else 0.0, -0.25)
    if pose == "fist":
        pts[4] = Point3(0.18 * side_sign, -0.35 if orientation == "forward" else 0.0, -0.15)
    else:
        pts[4] = Point3(0.78 * side_sign, -0.72 if orientation == "forward" else 0.0, -0.3)

    finger_map = (
        ("index", 5, 6, 7, 8),
        ("middle", 9, 10, 11, 12),
        ("ring", 13, 14, 15, 16),
        ("pinky", 17, 18, 19, 20),
    )
    ext_flags = {
        "open": {"index": True, "middle": True, "ring": True, "pinky": True},
        "fist": {"index": False, "middle": False, "ring": False, "pinky": False},
        "flick": {"index": True, "middle": True, "ring": False, "pinky": False},
        "relaxed": {"index": True, "middle": True, "ring": False, "pinky": False},
    }[pose]

    for name, mcp_i, pip_i, dip_i, tip_i in finger_map:
        m = pts[mcp_i]
        is_ext = ext_flags[name]
        if is_ext:
            pts[pip_i] = Point3(m.x + finger_dir[0] * 0.35, m.y + finger_dir[1] * 0.35, m.z + finger_dir[2] * 0.35)
            pts[dip_i] = Point3(m.x + finger_dir[0] * 0.65, m.y + finger_dir[1] * 0.65, m.z + finger_dir[2] * 0.65)
            pts[tip_i] = Point3(m.x + finger_dir[0] * 0.95, m.y + finger_dir[1] * 0.95, m.z + finger_dir[2] * 0.95)
        else:
            pts[pip_i] = Point3(m.x + finger_dir[0] * 0.25, m.y + finger_dir[1] * 0.25, m.z + finger_dir[2] * 0.25 - 0.12)
            pts[dip_i] = Point3(m.x + curl_offset[0] * 0.7, m.y + curl_offset[1] * 0.7, m.z + curl_offset[2] * 0.7)
            pts[tip_i] = Point3(m.x + curl_offset[0], m.y + curl_offset[1], m.z + curl_offset[2])

    return [Point3(cx + p.x * scale, cy + p.y * scale, p.z * scale) for p in pts]


def make_snapshot(
    slot_id: int = 0,
    handedness: str = "Right",
    palm_center: tuple[float, float] = (0.5, 0.5),
    is_open: bool = True,
    is_fist: bool = False,
    is_flick: bool = False,
    is_relaxed: bool = False,
    palm_normal: tuple[float, float, float] = (0.0, 0.0, -1.0),
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    peak_speed: float = 0.0,
    z_velocity: float = 0.0,
    circularity: float = 0.0,
    curvature: float = 1.0,
    horizontal_span: float = 0.0,
    vertical_span: float = 0.0,
    hold_duration: float = 0.0,
) -> HandSnapshot:
    lm = tuple(make_hand_landmarks(palm_center[0], palm_center[1], handedness=handedness))
    px = tuple((int(p.x * 1280), int(p.y * 720)) for p in lm)
    return HandSnapshot(
        slot_id=slot_id,
        handedness=handedness,
        confidence=0.95,
        landmarks=lm,
        landmarks_px=px,
        wrist=(palm_center[0], palm_center[1] + 0.08),
        palm_center=palm_center,
        palm_scale=0.14,
        finger_extended={"thumb": is_open, "index": is_open or is_flick, "middle": is_open or is_flick, "ring": is_open, "pinky": is_open},
        finger_curl={"thumb": 0.1, "index": 0.1 if (is_open or is_flick) else 0.9, "middle": 0.1 if (is_open or is_flick) else 0.9, "ring": 0.1 if is_open else 0.9, "pinky": 0.1 if is_open else 0.9},
        is_open_palm=is_open,
        is_fist=is_fist,
        is_flick_pose=is_flick,
        is_relaxed=is_relaxed,
        palm_normal=palm_normal,
        vx=vx,
        vy=vy,
        speed=speed or math.hypot(vx, vy),
        peak_speed=peak_speed or speed or math.hypot(vx, vy),
        z_velocity=z_velocity,
        circularity=circularity,
        circular_direction=1,
        curvature=curvature,
        horizontal_span=horizontal_span,
        vertical_span=vertical_span,
        hold_duration=hold_duration,
        trail_px=((540, 360), (600, 330), (660, 310)),
    )


def run_frames(classifier: GestureClassifier, hands, inter, count: int = 8, start_t: float = 0.0):
    pred = None
    for i in range(count):
        pred = classifier.classify(hands, inter, start_t + i * (1.0 / 30.0))
    return pred


class GeometryTests(unittest.TestCase):
    def test_palm_normals_corrected_for_both_hands(self):
        for hand in ("Right", "Left"):
            fwd = compute_palm_normal(make_hand_landmarks(handedness=hand, orientation="forward"), hand)
            self.assertLess(fwd[2], -0.8, f"{hand} forward palm should face camera (-z), got {fwd}")
            up = compute_palm_normal(make_hand_landmarks(handedness=hand, orientation="up"), hand)
            self.assertLess(up[1], -0.8, f"{hand} upward palm should point up (-y), got {up}")
            down = compute_palm_normal(make_hand_landmarks(handedness=hand, orientation="down"), hand)
            self.assertGreater(down[1], 0.8, f"{hand} downward palm should point down (+y), got {down}")

    def test_finger_states_open_fist_flick(self):
        ext_o, _ = compute_finger_states(make_hand_landmarks(pose="open"), 0.14)
        self.assertTrue(all(ext_o[k] for k in ("index", "middle", "ring", "pinky")))

        ext_f, _ = compute_finger_states(make_hand_landmarks(pose="fist"), 0.14)
        self.assertFalse(any(ext_f[k] for k in ("index", "middle", "ring", "pinky")))

        ext_k, _ = compute_finger_states(make_hand_landmarks(pose="flick"), 0.14)
        self.assertTrue(ext_k["index"] and ext_k["middle"])
        self.assertFalse(ext_k["ring"] or ext_k["pinky"])

    def test_tracker_rolling_circularity_and_reset(self):
        tracker = HandTracker(headless=True)
        snaps = []
        for i in range(15):
            a = (i / 14.0) * math.tau * 0.9
            lm = make_hand_landmarks(0.5 + math.cos(a) * 0.12, 0.5 + math.sin(a) * 0.12, pose="open")
            snaps, _ = tracker.update_from_landmarks([(lm, "Right", 0.95)], 1280, 720, 1.0 + i / 30.0)
        self.assertEqual(len(snaps), 1)
        self.assertGreater(snaps[0].circularity, 0.55)
        self.assertEqual(len(snaps[0].trail_px), 15)
        tracker.reset_trails()
        self.assertTrue(all(len(t.trail_px) == 0 for t in tracker.tracks.values()))


class AllSixteenMovesTests(unittest.TestCase):
    def _assert_move(self, expected_element: str, expected_move: str, hands, inter=None, focus=None):
        clf = GestureClassifier()
        clf.set_focus_element(focus)
        pred = run_frames(clf, hands, inter or InterHandState(count=len(hands)))
        self.assertEqual(pred.element, expected_element, f"Expected {expected_element}/{expected_move}, got {pred}")
        self.assertEqual(pred.move_name, expected_move, f"Expected {expected_element}/{expected_move}, got {pred}")
        self.assertGreaterEqual(pred.confidence, 0.42)

    # --- FIRE (4) ---
    def test_fire_palm_thrust(self):
        h = make_snapshot(is_open=True, palm_normal=(0.0, 0.0, -1.0), z_velocity=1.1, peak_speed=1.2)
        self._assert_move("Fire", "Palm Thrust", [h])

    def test_fire_whip_arc(self):
        h = make_snapshot(palm_center=(0.5, 0.30), speed=0.95, curvature=1.45, palm_normal=(0.3, 0.0, -0.2))
        self._assert_move("Fire", "Whip Arc", [h])

    def test_fire_finger_flick_spark(self):
        h = make_snapshot(is_open=False, is_flick=True, peak_speed=0.92, speed=0.45)
        self._assert_move("Fire", "Finger-Flick Spark", [h])

    def test_fire_sweeping_crescent(self):
        h = make_snapshot(palm_center=(0.5, 0.62), vx=0.95, vy=0.05, horizontal_span=0.38, is_open=False)
        self._assert_move("Fire", "Sweeping Crescent", [h])

    # --- WATER (4) ---
    def test_water_spiral_pull(self):
        a = make_snapshot(0, "Left", (0.38, 0.5), is_open=False, is_relaxed=True, circularity=0.82)
        b = make_snapshot(1, "Right", (0.62, 0.5), is_open=False, is_relaxed=True, circularity=0.80)
        self._assert_move("Water", "Spiral Pull", [a, b], InterHandState(2, distance=0.24, velocity=-0.12))

    def test_water_wave_redirect(self):
        a = make_snapshot(0, "Left", (0.35, 0.55), is_open=True, vy=-0.55, palm_normal=(0.0, -0.5, -0.2))
        b = make_snapshot(1, "Right", (0.65, 0.52), is_open=True, palm_normal=(0.0, 0.0, -0.95))
        self._assert_move("Water", "Wave Redirect", [a, b], InterHandState(2, distance=0.30))

    def test_water_mist_lift(self):
        a = make_snapshot(0, "Left", (0.38, 0.52), is_open=True, vy=-0.28, palm_normal=(0.0, -0.92, -0.1))
        b = make_snapshot(1, "Right", (0.62, 0.52), is_open=True, vy=-0.26, palm_normal=(0.0, -0.92, -0.1))
        self._assert_move("Water", "Mist Lift", [a, b], InterHandState(2, distance=0.24))

    def test_water_whip_splash(self):
        h = make_snapshot(palm_center=(0.5, 0.72), is_open=False, speed=0.55, peak_speed=1.35)
        self._assert_move("Water", "Whip Splash", [h])

    # --- AIR (4) ---
    def test_air_circular_palm_redirection(self):
        h = make_snapshot(is_open=True, circularity=0.88, palm_normal=(0.2, 0.2, -0.2))
        self._assert_move("Air", "Circular Palm Redirection", [h])

    def test_air_upward_gust_sweep(self):
        a = make_snapshot(0, "Left", (0.34, 0.45), is_open=True, vy=-0.75, speed=0.78)
        b = make_snapshot(1, "Right", (0.66, 0.45), is_open=True, vy=-0.72, speed=0.75)
        self._assert_move("Air", "Upward Gust Sweep", [a, b], InterHandState(2, distance=0.32))

    def test_air_fingertip_vortex_spin(self):
        a = make_snapshot(0, "Left", (0.40, 0.5), is_open=False, is_relaxed=True, circularity=0.62, palm_normal=(0.8, 0.0, 0.0))
        b = make_snapshot(1, "Right", (0.60, 0.5), is_open=False, is_relaxed=True, circularity=0.62, palm_normal=(-0.8, 0.0, 0.0))
        self._assert_move("Air", "Fingertip Vortex Spin", [a, b], InterHandState(2, distance=0.20, facing_each_other=True), focus="Air")

    def test_air_evasive_arc(self):
        a = make_snapshot(0, "Left", (0.20, 0.5), is_open=True, vx=-0.85)
        b = make_snapshot(1, "Right", (0.80, 0.5), is_open=True, vx=0.85)
        self._assert_move("Air", "Evasive Arc", [a, b], InterHandState(2, distance=0.60, horizontal_separation=0.60))

    # --- EARTH (4) ---
    def test_earth_grounded_fist_punch(self):
        h = make_snapshot(is_open=False, is_fist=True, vy=1.15, vx=0.05)
        self._assert_move("Earth", "Grounded Fist Punch", [h])

    def test_earth_rock_levitation_hold(self):
        h = make_snapshot(is_open=True, palm_normal=(0.0, -0.95, 0.0), speed=0.03, hold_duration=0.85)
        self._assert_move("Earth", "Rock-Levitation Hold", [h])

    def test_earth_downward_palm_slam(self):
        h = make_snapshot(is_open=True, vy=1.25, vx=0.05, palm_normal=(0.0, 0.88, -0.1))
        self._assert_move("Earth", "Downward Palm Slam", [h])

    def test_earth_stone_wall_push(self):
        a = make_snapshot(0, "Left", (0.35, 0.5), is_open=True, palm_normal=(0.0, 0.0, -0.95), z_velocity=0.55)
        b = make_snapshot(1, "Right", (0.65, 0.5), is_open=True, palm_normal=(0.0, 0.0, -0.95), z_velocity=0.52)
        self._assert_move("Earth", "Stone-Wall Push", [a, b], InterHandState(2, distance=0.30, velocity=0.05))


class HUDAndSmoothingTests(unittest.TestCase):
    def test_cooldown_prevents_single_frame_flicker(self):
        clf = GestureClassifier(cooldown_seconds=0.4)
        fist = [make_snapshot(is_open=False, is_fist=True, vy=1.2)]
        pred = run_frames(clf, fist, InterHandState(1), count=8, start_t=0.0)
        self.assertEqual(pred.move_name, "Grounded Fist Punch")
        # Brief 1-frame rival gesture should not immediately overwrite active move
        flick = [make_snapshot(is_open=False, is_flick=True, peak_speed=0.6)]
        pred2 = clf.classify(flick, InterHandState(1), 0.28)
        self.assertEqual(pred2.move_name, "Grounded Fist Punch")

    def test_hud_renderer_outputs_palette_annotated_frame(self):
        renderer = HUDRenderer()
        frame = np.full((720, 1280, 3), (14, 18, 24), dtype=np.uint8)
        h = make_snapshot(is_open=True, palm_normal=(0.0, 0.0, -1.0), z_velocity=1.0, speed=0.8)
        clf = GestureClassifier()
        pred = run_frames(clf, [h], InterHandState(1))
        out = renderer.render(frame, [h], InterHandState(1), pred, 1.0 / 30.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertFalse(np.array_equal(out, frame))
        # Ensure Fire crimson badge color is visible in HUD region
        badge_patch = out[28:50, 30:120]
        target = np.array(ELEMENT_COLORS["Fire"]["primary"], dtype=np.float32)
        self.assertTrue(np.any(np.linalg.norm(badge_patch.astype(np.float32) - target, axis=2) < 8.0))
        renderer.reset()
        self.assertEqual(len(renderer._particles), 0)


if __name__ == "__main__":
    unittest.main()
