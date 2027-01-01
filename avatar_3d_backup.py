"""
Avatar 3D — live webcam + procedural 3D elemental VFX.

First milestone:
 OpenCV captures and mirrors the webcam.
 MediaPipe Hands tracks up to two hands.
 Panda3D displays the webcam as a live background texture.
 Separate procedural air, water, fire and earth renderers follow each palm.
 Hand speed controls effect intensity.
 Keys 1–4 switch elements; Q/Esc exits.

Run with the avatar-env Python:
    python avatar_3d.py

This is the new renderer prototype. It intentionally leaves YOLO and Qwen
out of the render loop until the webcam + Panda3D pipeline is stable.
"""

import math
import random
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from air_effect import AirEffect
from earth_effect import EarthEffect
from effect_common import MAX_EFFECT_SPEED, OneEuroFilter, make_sphere
from fire_effect import FireEffect
from water_effect import WaterEffect
from elemental_ui import ElementalUI
from hand_interaction import HandInteractionController
from performance_manager import PerformanceManager

from direct.showbase.ShowBase import ShowBase
from direct.task import Task
from panda3d.core import (
    AmbientLight,
    CardMaker,
    DirectionalLight,
    OrthographicLens,
    Texture,
    TransparencyAttrib,
    Vec4,
    WindowProperties,
    loadPrcFileData,
)

loadPrcFileData("", "window-title Avatar 3D — Elemental Bending")
loadPrcFileData("", "sync-video false")
loadPrcFileData("", "show-frame-rate-meter true")
loadPrcFileData("", "audio-library-name null")
loadPrcFileData("", "framebuffer-srgb false")
loadPrcFileData("", "textures-power-2 none")

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
MAX_HANDS = 2
MAX_HAND_SPEED = 1800.0
MATCH_DISTANCE = 0.25
WORLD_HEIGHT = 9.0
CAMERA_DISTANCE = 30.0
TRACKING_GRACE_SECONDS = 0.18


@dataclass
class HandState:
    hand_id: int
    x: float
    z: float
    vx: float
    vz: float
    speed: float
    ax: float = 0.0
    az: float = 0.0
    rotation: float = 0.0
    tracked: bool = True
    pinch_ratio: float = 1.0
    charge: float = 0.0
    pinching: bool = False
    fist: bool = False
    open_palm: bool = False
    gesture: str = "RELAXED"
    confidence: float = 0.0
    cast_event: bool = False
    cast_strength: float = 0.0
    cast_dx: float = 0.0
    cast_dz: float = 1.0
    tip_x: float = 0.0
    tip_z: float = 0.0
    palm_dx: float = 0.0
    palm_dz: float = 1.0
    flick_pose: bool = False


# ---------------------------------------------------------------------
# PER-HAND ELEMENTAL EFFECT
# ---------------------------------------------------------------------

class HandEffect:
    def __init__(self, parent, hand_id, element):
        self.root = parent.attachNewNode(f"hand-effect-{hand_id}")
        self.hand_id = hand_id
        self.element = None
        self.particles = []
        self.follow_pos = None
        self.follow_velocity = np.zeros(2, dtype=np.float32)
        self.still_time = 0.0
        self.tracking_present = True
        self.transition_duration = 0.22
        self.transition_remaining = 0.0

        rng = random.Random(1000 + hand_id)
        for i in range(44):
            size = rng.uniform(0.025, 0.075)
            self.particles.append({
                "phase": rng.random() * math.tau,
                "radius": rng.uniform(0.55, 1.65),
                "height": rng.uniform(-0.75, 0.75),
                "size": size,
                "drop_age": -1.0,
                "drop_pos": np.zeros(2, dtype=np.float32),
                "drop_vel": np.zeros(2, dtype=np.float32),
                "node": make_sphere(
                    self.root, f"detail-{i}", (1.0, 1.0, 1.0, 1.0),
                    size),
            })

        self.renderers = {
            "air": AirEffect(self.root, self.particles, hand_id),
            "water": WaterEffect(self.root, self.particles, hand_id),
            "fire": FireEffect(self.root, self.particles, hand_id),
            "earth": EarthEffect(self.root, hand_id),
        }
        self.set_element(element)

    def set_element(self, element):
        if element == self.element:
            return
        if self.element is not None:
            self.transition_remaining = self.transition_duration
        self.element = element
        self.follow_pos = None
        self.follow_velocity.fill(0.0)
        self.still_time = 0.0
        for name, renderer in self.renderers.items():
            renderer.set_active(name == element and self.tracking_present)
        if element == "earth":
            for item in self.particles:
                item["node"].hide()

    def set_tracking_present(self, present):
        if present == self.tracking_present:
            return
        self.tracking_present = present
        for name, renderer in self.renderers.items():
            if present and getattr(renderer, "active", False) != (
                    name == self.element):
                renderer.set_active(name == self.element)
            set_tracking_present = getattr(renderer, "set_tracking_present", None)
            if set_tracking_present is not None:
                set_tracking_present(present)

    def _follow_hand(self, hand, dt):
        target = np.array((hand.x, hand.z), dtype=np.float32)
        if self.follow_pos is None:
            self.follow_pos = target.copy()
        steps = max(1, math.ceil(dt / 0.01))
        step = dt / steps
        for _ in range(steps):
            acceleration = ((target - self.follow_pos) * 78.0
                            - self.follow_velocity * 16.0)
            self.follow_velocity += acceleration * step
            self.follow_pos += self.follow_velocity * step
        self.root.setPos(float(self.follow_pos[0]), 0,
                         float(self.follow_pos[1]))
        return self.follow_pos

    def update(self, now, hand, element, dt=1 / 60,
               pair_scale=1.0, pair_center=None, draw_pair_orb=True,
               presence=1.0, air_scale=1.0):
        self.set_element(element)
        dt = min(max(dt, 1e-4), 0.1)
        self.transition_remaining = max(0.0, self.transition_remaining - dt)
        transition_alpha = (1.0 - self.transition_remaining
                    / self.transition_duration)
        effect_presence = presence * min(max(transition_alpha, 0.0), 1.0)
        if element == "water":
            self.renderers["water"].update(
                now, dt, hand, pair_scale, pair_center, draw_pair_orb,
            effect_presence)
            return

        origin = self._follow_hand(hand, dt)
        speed_factor = min(math.hypot(hand.vx, hand.vz) / 8.0, 1.0)
        self.still_time = (self.still_time + dt if speed_factor < 0.08
                           else 0.0)
        if element == "air":
            self.renderers["air"].update(
                now, dt, hand, origin, speed_factor, effect_presence,
                air_scale, pair_center)
        elif element == "fire":
            self.renderers["fire"].update(
                now, dt, hand, origin, speed_factor, effect_presence,
                pair_scale)
        else:
            self.renderers["earth"].update(
                now, dt, hand, speed_factor, self.still_time, effect_presence,
                pair_scale, pair_center, origin)

    def destroy(self):
        for renderer in self.renderers.values():
            destroy = getattr(renderer, "destroy", None)
            if destroy is not None:
                destroy()
        self.root.removeNode()

    def set_quality(self, factor):
        for renderer in self.renderers.values():
            set_quality = getattr(renderer, "set_quality", None)
            if set_quality is not None:
                set_quality(factor)


# ---------------------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------------------

class Avatar3D(ShowBase):
    def __init__(self):
        super().__init__()
        self.enableParticles()
        self.disableMouse()
        self.setBackgroundColor(0.015, 0.02, 0.035, 1)

        props = WindowProperties()
        props.setSize(CAMERA_WIDTH, CAMERA_HEIGHT)
        props.setTitle("Avatar 3D — Live Elemental Bending")
        if hasattr(self.win, "requestProperties"):  # not offscreen
            self.win.requestProperties(props)

        self.element = "air"
        self.started = time.perf_counter()
        self.last_frame_time = self.started
        self.previous = {}
        self.position_filters = {}
        self.previous_velocities = {}
        self.filtered_accelerations = {}
        self.hand_angles = {}
        self.last_seen = {}
        self.last_hand_states = {}
        self.effects = {}
        self.next_hand_id = 0
        self.frame_count = 0

        self.webcam = cv2.VideoCapture(CAMERA_INDEX)
        if not self.webcam.isOpened():
            raise RuntimeError(
                f"Cannot open webcam index {CAMERA_INDEX}. "
                "Close other apps using the camera and try again."
            )
        self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.hand_tracker = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            model_complexity=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

        self._setup_webcam_background()
        self._setup_3d_scene()
        self._setup_lighting()
        self.interactions = HandInteractionController()
        self.performance = PerformanceManager()
        self.manual_cast_requested = False
        self.debug_mode = False
        self.ui = ElementalUI(
            self.aspect2d, self.set_element, self.set_quality, self.set_debug)
        self.ui.set_element(self.element)

        self.accept("1", self.set_element, ["fire"])
        self.accept("2", self.set_element, ["water"])
        self.accept("3", self.set_element, ["earth"])
        self.accept("4", self.set_element, ["air"])
        # Handle AZERTY number-row characters as well as literal digits.
        self.buttonThrowers[0].node().setKeystrokeEvent("keystroke")
        self.accept("keystroke", self.on_key)
        self.accept("escape", self.user_exit)
        self.accept("q", self.user_exit)
        self.accept("space", self.cast_active)
        self.accept("r", self.reset_effects)
        self.accept("d", self.toggle_debug)

        self.taskMgr.add(self.update_frame, "avatar-update")
        print("\nAVATAR 3D READY")
        print("1 FIRE | 2 WATER | 3 EARTH | 4 AIR | SPACE CAST | R RESET | D DEBUG | Q/ESC QUIT")

    def _setup_webcam_background(self):
        self.webcam_texture = Texture("live-webcam")
        self.webcam_texture.setup2dTexture(
            CAMERA_WIDTH, CAMERA_HEIGHT,
            Texture.T_unsigned_byte, Texture.F_rgba
        )
        self.webcam_texture.setMinfilter(Texture.FT_linear)
        self.webcam_texture.setMagfilter(Texture.FT_linear)

        maker = CardMaker("webcam-background")
        maker.setFrameFullscreenQuad()
        # render2d draws over the 3D scene, so use render2dp and draw first.
        self.cam2dp.node().getDisplayRegion(0).setSort(-20)
        self.webcam_card = self.render2dp.attachNewNode(maker.generate())
        self.webcam_card.setTexture(self.webcam_texture)
        self.webcam_card.setDepthWrite(False)
        self.webcam_card.setDepthTest(False)
        self.webcam_card.setLightOff(1)

    def _setup_3d_scene(self):
        lens = OrthographicLens()
        aspect = CAMERA_WIDTH / CAMERA_HEIGHT
        lens.setFilmSize(WORLD_HEIGHT * aspect, WORLD_HEIGHT)
        lens.setNearFar(0.1, 100)
        self.cam.node().setLens(lens)
        self.cam.setPos(0, -CAMERA_DISTANCE, 0)
        self.cam.lookAt(0, 0, 0)

        self.vfx_root = self.render.attachNewNode("vfx-root")
        self.vfx_root.setTransparency(TransparencyAttrib.MAlpha)

    def _setup_lighting(self):
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(0.8, 0.8, 0.9, 1))
        ambient_np = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_np)

        key = DirectionalLight("key")
        key.setColor(Vec4(0.8, 0.9, 1.0, 1))
        key_np = self.render.attachNewNode(key)
        key_np.setHpr(-35, -45, 0)
        self.render.setLight(key_np)

    def on_key(self, char):
        layout_keys = {
            "1": "fire", "&": "fire", "f": "fire",
            "2": "water", "é": "water", "w": "water",
            "3": "earth", '"': "earth", "e": "earth",
            "4": "air", "'": "air", "a": "air",
        }
        element = layout_keys.get(char.lower())
        if element is not None:
            self.set_element(element)

    def set_element(self, element):
        if element == self.element:
            return
        self.element = element
        print(f"[AVATAR 3D] {element.upper()}BENDING ACTIVATED")
        self.ui.set_element(element)
        for effect in self.effects.values():
            effect.set_element(element)

    def set_quality(self, quality):
        self.performance.set_quality(quality)
        for effect in self.effects.values():
            effect.set_quality(self.performance.particle_factor)
        self.ui.set_quality(quality)

    def set_debug(self, enabled):
        self.debug_mode = bool(enabled)

    def toggle_debug(self):
        self.ui.set_debug(not self.ui.debug)

    def cast_active(self):
        self.manual_cast_requested = True

    def reset_effects(self):
        for effect in self.effects.values():
            effect.destroy()
        self.effects.clear()
        self.last_hand_states.clear()
        self.interactions.reset()

    @staticmethod
    def _fit_frame(frame):
        """Center-crop to the window aspect, then resize without stretching."""
        h, w = frame.shape[:2]
        target = CAMERA_WIDTH / CAMERA_HEIGHT
        if w / h > target:
            crop_w = int(h * target)
            x0 = (w - crop_w) // 2
            frame = frame[:, x0:x0 + crop_w]
        else:
            crop_h = int(w / target)
            y0 = (h - crop_h) // 2
            frame = frame[y0:y0 + crop_h, :]
        return cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

    def _match_hand(self, x, y, used, now):
        """Return the ID of the nearest previous hand, or a new ID."""
        best_id, best_dist = None, CAMERA_WIDTH * MATCH_DISTANCE
        for hand_id, (old_x, old_y, _) in self.previous.items():
            if now - self.last_seen.get(hand_id, now) > TRACKING_GRACE_SECONDS:
                continue
            dist = math.hypot(x - old_x, y - old_y)
            if hand_id not in used and dist < best_dist:
                best_id, best_dist = hand_id, dist
        if best_id is None:
            best_id = self.next_hand_id
            self.next_hand_id += 1
        return best_id

    def _read_and_track(self):
        ok, frame = self.webcam.read()
        if not ok:
            return None, []

        frame = cv2.flip(self._fit_frame(frame), 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hand_tracker.process(rgb)

        detected = []
        active = set()
        now = time.perf_counter()

        # Drop stale filter state only after the short reacquisition grace.
        for old_id in list(self.previous):
            if now - self.last_seen.get(old_id, now) > TRACKING_GRACE_SECONDS:
                self.previous.pop(old_id, None)
                self.position_filters.pop(old_id, None)
                self.previous_velocities.pop(old_id, None)
                self.filtered_accelerations.pop(old_id, None)
                self.hand_angles.pop(old_id, None)

        landmark_sets = results.multi_hand_landmarks or []
        handedness_sets = results.multi_handedness or []
        for index, landmarks in enumerate(landmark_sets):
            palm_ids = (0, 5, 9, 13, 17)
            px = float(np.mean([landmarks.landmark[i].x for i in palm_ids]))
            py = float(np.mean([landmarks.landmark[i].y for i in palm_ids]))
            raw_x, raw_y = px * w, py * h

            hand_id = self._match_hand(raw_x, raw_y, active, now)
            active.add(hand_id)

            if hand_id in self.previous:
                old_x, old_y, old_t = self.previous[hand_id]
                dt = max(now - old_t, 0.001)
                filter_x, filter_y = self.position_filters[hand_id]
                sx = filter_x.update(raw_x / w, now) * w
                sy = filter_y.update(raw_y / h, now) * h
                vx_px = (sx - old_x) / dt
                vy_px = (sy - old_y) / dt
                speed = min(math.hypot(vx_px, vy_px), MAX_HAND_SPEED)
            else:
                sx, sy = raw_x, raw_y
                dt = 1 / 60
                vx_px = vy_px = speed = 0.0
                filter_x = OneEuroFilter()
                filter_y = OneEuroFilter()
                sx = filter_x.update(raw_x / w, now) * w
                sy = filter_y.update(raw_y / h, now) * h
                self.position_filters[hand_id] = (filter_x, filter_y)
            self.previous[hand_id] = (sx, sy, now)
            self.last_seen[hand_id] = now

            # Convert mirrored webcam pixel coordinates to Panda X/Z.
            world_width = WORLD_HEIGHT * w / h
            velocity = np.array((vx_px / w * world_width,
                                 -vy_px / h * WORLD_HEIGHT), dtype=np.float32)
            speed_world = float(np.linalg.norm(velocity))
            if speed_world > MAX_EFFECT_SPEED:
                velocity *= MAX_EFFECT_SPEED / speed_world
            previous_velocity = self.previous_velocities.get(
                hand_id, np.zeros(2, dtype=np.float32))
            raw_acceleration = (velocity - previous_velocity) / max(dt, 1e-3)
            acceleration_alpha = 1.0 - math.exp(-12.0 * max(dt, 1e-3))
            prior_acceleration = self.filtered_accelerations.get(
                hand_id, np.zeros(2, dtype=np.float32))
            acceleration = prior_acceleration + acceleration_alpha * (
                raw_acceleration - prior_acceleration)
            accel_len = float(np.linalg.norm(acceleration))
            if accel_len > 180.0:
                acceleration *= 180.0 / accel_len
            self.previous_velocities[hand_id] = velocity.copy()
            self.filtered_accelerations[hand_id] = acceleration.copy()

            lm0, lm9 = landmarks.landmark[0], landmarks.landmark[9]
            lm5, lm17 = landmarks.landmark[5], landmarks.landmark[17]
            raw_rotation = math.atan2(-(lm17.y - lm5.y), lm17.x - lm5.x)
            if hand_id in self.hand_angles:
                old_rotation = self.hand_angles[hand_id]
                angle_delta = (raw_rotation - old_rotation + math.pi) % math.tau - math.pi
                rotation = old_rotation + angle_delta * (1.0 - math.exp(-10.0 * dt))
            else:
                rotation = raw_rotation
            self.hand_angles[hand_id] = rotation

            # Handedness-independent palm forward vector (wrist -> middle MCP)
            palm_vec = np.array(
                ((lm9.x - lm0.x) * world_width, -(lm9.y - lm0.y) * WORLD_HEIGHT),
                dtype=np.float32,
            )
            palm_len = float(np.linalg.norm(palm_vec))
            if palm_len > 1e-4:
                palm_vec /= palm_len
            else:
                palm_vec = np.array((0.0, 1.0), dtype=np.float32)

            # Fingertip anchor (average of index and middle tips) for sparks/whips
            tip_px_x = (landmarks.landmark[8].x + landmarks.landmark[12].x) * 0.5
            tip_px_y = (landmarks.landmark[8].y + landmarks.landmark[12].y) * 0.5
            tip_world_x = (tip_px_x - 0.5) * world_width
            tip_world_z = (0.5 - tip_px_y) * WORLD_HEIGHT

            # Detect Fire Panel 3 Finger-Flick pose (index+middle extended, ring+pinky curled)
            wrist_pt = landmarks.landmark[0]
            def _ext(t_i, p_i):
                return (math.hypot(landmarks.landmark[t_i].x - wrist_pt.x,
                                   landmarks.landmark[t_i].y - wrist_pt.y)
                        > math.hypot(landmarks.landmark[p_i].x - wrist_pt.x,
                                     landmarks.landmark[p_i].y - wrist_pt.y) * 1.09)
            flick_pose = _ext(8, 6) and _ext(12, 10) and not _ext(16, 14) and not _ext(20, 18)

            confidence = 1.0
            if index < len(handedness_sets):
                classes = handedness_sets[index].classification
                if classes:
                    confidence = float(classes[0].score)
            interaction = self.interactions.update(
                hand_id, landmarks.landmark, dt, confidence)
            cast_direction = velocity.copy()
            cast_len = float(np.linalg.norm(cast_direction))
            if cast_len > 0.8:
                cast_direction /= cast_len
            else:
                cast_direction = palm_vec.copy()

            hand_state = HandState(
                hand_id,
                (sx / w - 0.5) * world_width,
                (0.5 - sy / h) * WORLD_HEIGHT,
                float(velocity[0]),
                float(velocity[1]),
                speed,
                float(acceleration[0]),
                float(acceleration[1]),
                rotation,
                True,
                interaction.pinch_ratio,
                interaction.charge,
                interaction.pinching,
                interaction.fist,
                interaction.open_palm,
                interaction.gesture,
                interaction.confidence,
                interaction.cast_event,
                interaction.cast_strength,
                float(cast_direction[0]),
                float(cast_direction[1]),
                float(tip_world_x),
                float(tip_world_z),
                float(palm_vec[0]),
                float(palm_vec[1]),
                bool(flick_pose),
            )
            detected.append(hand_state)
            self.last_hand_states[hand_id] = hand_state

            # Draw the hand skeleton on the camera frame.
            self.mp_draw.draw_landmarks(
                frame, landmarks, self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style(),
            )
            if self.debug_mode:
                thumb = landmarks.landmark[4]
                index_tip = landmarks.landmark[8]
                cv2.circle(frame, (int(px * w), int(py * h)),
                           7, (255, 230, 80), -1)
                cv2.line(frame,
                         (int(thumb.x * w), int(thumb.y * h)),
                         (int(index_tip.x * w), int(index_tip.y * h)),
                         (255, 220, 80), 2)
                cv2.putText(
                    frame,
                    f"{interaction.gesture} {interaction.pinch_ratio:.2f} "
                    f"v={speed:.0f} a={np.linalg.norm(acceleration):.1f} "
                    f"c={confidence:.2f}",
                    (int(px * w) + 10, int(py * h) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 245, 210), 2)

        return frame, detected

    def _update_webcam_texture(self, frame):
        # Panda3D Texture.setRamImage() expects native BGRA byte order for F_rgba.
        bgra = cv2.cvtColor(cv2.flip(frame, 0), cv2.COLOR_BGR2BGRA)
        self.webcam_texture.setRamImage(bgra.tobytes())

    def update_frame(self, task):
        frame, hands = self._read_and_track()
        if frame is None:
            print("[CAMERA] Frame capture failed.")
            return Task.cont

        self._update_webcam_texture(frame)
        frame_time = time.perf_counter()
        dt = min(max(frame_time - self.last_frame_time, 1e-4), 0.1)
        self.last_frame_time = frame_time
        now = frame_time - self.started
        fps = self.performance.update(dt)
        if self.performance.quality_changed:
            for effect in self.effects.values():
                effect.set_quality(self.performance.particle_factor)
            self.ui.set_quality(self.performance.quality)
        active_ids = set()

        if hands and self.manual_cast_requested:
            for hand in hands:
                hand.cast_event = True
                hand.cast_strength = max(hand.charge, 0.65)
            self.manual_cast_requested = False

        pair_scale = 1.0
        pair_center = None
        air_vortex_scale = 1.0
        if len(hands) == 2:
            delta = np.array((hands[0].x - hands[1].x,
                              hands[0].z - hands[1].z), dtype=np.float32)
            distance = float(np.linalg.norm(delta))
            separation = min(max(distance / 2.0, 0.0), 1.0)
            pair_scale = 1.0 + 0.65 * separation * separation * (3.0 - 2.0 * separation)
            air_vortex_scale = 0.85 + separation * 0.95
            pair_center = ((hands[0].x + hands[1].x) * 0.5,
                           (hands[0].z + hands[1].z) * 0.5)
        pinching_hands = [hand.hand_id for hand in hands if hand.pinching]
        pair_orb_owner = min(
            pinching_hands or [hand.hand_id for hand in hands], default=None)

        for hand in hands:
            active_ids.add(hand.hand_id)
            if hand.hand_id not in self.effects:
                self.effects[hand.hand_id] = HandEffect(
                    self.vfx_root, hand.hand_id, self.element
                )
                self.effects[hand.hand_id].set_quality(
                    self.performance.particle_factor)
            self.effects[hand.hand_id].set_tracking_present(True)
            self.effects[hand.hand_id].update(
                now, hand, self.element, dt, pair_scale, pair_center,
                hand.hand_id == pair_orb_owner, 1.0, air_vortex_scale)

        for old_id in list(self.effects):
            if old_id not in active_ids:
                last_seen = self.last_seen.get(old_id, frame_time)
                missing = frame_time - last_seen
                previous_hand = self.last_hand_states.get(old_id)
                if missing <= TRACKING_GRACE_SECONDS and previous_hand is not None:
                    decay = math.exp(-dt * 8.0)
                    ghost = HandState(
                        old_id,
                        previous_hand.x + previous_hand.vx * dt,
                        previous_hand.z + previous_hand.vz * dt,
                        previous_hand.vx * decay,
                        previous_hand.vz * decay,
                        previous_hand.speed * decay,
                        previous_hand.ax * decay,
                        previous_hand.az * decay,
                        previous_hand.rotation,
                        False,
                    )
                    self.last_hand_states[old_id] = ghost
                    self.effects[old_id].set_tracking_present(False)
                    presence = max(0.0, 1.0 - missing / TRACKING_GRACE_SECONDS)
                    self.effects[old_id].update(
                        now, ghost, self.element, dt, 1.0, None, True, presence)
                    active_ids.add(old_id)
                else:
                    self.effects[old_id].destroy()
                    del self.effects[old_id]
                    self.last_seen.pop(old_id, None)
                    self.last_hand_states.pop(old_id, None)
                    self.interactions.forget(old_id)

        particle_count = PerformanceManager.count_particle_capacity(self.effects)
        self.ui.update(now, self.element, hands, fps, particle_count)

        self.frame_count += 1
        if self.frame_count % 120 == 0:
            print(
                f"[RUNNING] element={self.element.upper()} "
                f"hands={len(hands)} fps={fps:.1f} "
                f"particle_pool={particle_count} "
                f"quality={self.performance.quality}"
            )
        return Task.cont

    def user_exit(self):
        self.taskMgr.stop()

    def destroy(self):
        # Closing the window can call destroy() twice, so release only once.
        try:
            if getattr(self, "ui", None):
                self.ui.destroy()
            for effect in getattr(self, "effects", {}).values():
                effect.destroy()
            if hasattr(self, "effects"):
                self.effects.clear()
            if getattr(self, "webcam", None):
                self.webcam.release()
                self.webcam = None
            if getattr(self, "hand_tracker", None):
                self.hand_tracker.close()
                self.hand_tracker = None
        finally:
            super().destroy()


if __name__ == "__main__":
    app = Avatar3D()
    try:
        app.run()
    finally:
        app.destroy()
