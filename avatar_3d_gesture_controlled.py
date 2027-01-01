"""
Avatar 3D — live webcam + procedural 3D elemental VFX.

First milestone:
- OpenCV captures and mirrors the webcam.
- MediaPipe Hands tracks up to two hands.
- Panda3D displays the webcam as a live background texture.
- Procedural 3D rings, particles, water orbs, fire motes and earth rocks
  follow each tracked palm.
- Hand speed controls effect intensity.
- Keys 1–4 switch elements; Q/Esc exits.

Run with the avatar-env Python:
    python avatar_3d.py

This is the new renderer prototype. It intentionally leaves YOLO and Qwen
out of the render loop until the webcam + Panda3D pipeline is stable.
"""

import math
import random
import time
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from direct.showbase.ShowBase import ShowBase
from direct.task import Task
from panda3d.core import (
    AmbientLight,
    CardMaker,
    DirectionalLight,
    Geom,
    GeomNode,
    GeomPoints,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    NodePath,
    OrthographicLens,
    Point3,
    Texture,
    TextureStage,
    TransparencyAttrib,
    Vec3,
    Vec4,
    WindowProperties,
    loadPrcFileData,
)

# Set Panda3D defaults before ShowBase creates the window.
loadPrcFileData("", "window-title Avatar 3D — Elemental Bending")
loadPrcFileData("", "sync-video false")
loadPrcFileData("", "show-frame-rate-meter true")
loadPrcFileData("", "audio-library-name null")
loadPrcFileData("", "framebuffer-srgb false")


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
MAX_HANDS = 2
SMOOTHING = 0.30
MAX_HAND_SPEED = 1800.0

ELEMENTS = ("air", "water", "fire", "earth")
ELEMENT_COLORS = {
    "air":   (0.78, 0.93, 1.00, 0.92),
    "water": (0.12, 0.62, 1.00, 0.92),
    "fire":  (1.00, 0.30, 0.045, 0.95),
    "earth": (0.38, 0.72, 0.39, 0.95),
}

# The orthographic camera maps the hand image into this virtual plane.
WORLD_HEIGHT = 9.0
CAMERA_DISTANCE = 30.0


@dataclass
class HandState:
    hand_id: int
    x: float
    z: float
    vx: float
    vz: float
    speed: float
    move: str = "Tracking"
    confidence: float = 0.0


# ---------------------------------------------------------------------
# COMPUTER-VISION GESTURE CLASSIFIER
# ---------------------------------------------------------------------

class GestureClassifier:
    """Temporal, confidence-gated bending classifier for webcam landmarks.

    Uses normalized landmark geometry and a short wrist trajectory. It is a
    heuristic controller, not a trained action-recognition model.
    """
    def __init__(self, history_size=18, cooldown=0.85):
        self.history = {}
        self.history_size = history_size
        self.cooldown = cooldown
        self.last_event = 0.0
        self.pending = None
        self.pending_frames = 0
        self.last_move = "Ready"
        self.last_confidence = 0.0

    @staticmethod
    def _dist(a, b):
        return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))

    def _features(self, hand_id, landmarks, now):
        pts = [(float(p.x), float(p.y), float(p.z)) for p in landmarks.landmark]
        wrist = pts[0]
        finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        extended = []
        for tip, pip in finger_pairs:
            extended.append(self._dist(pts[tip], wrist) > self._dist(pts[pip], wrist) * 1.12)
        thumb_extended = self._dist(pts[4], pts[5]) > self._dist(pts[3], pts[5]) * 1.10
        open_count = sum(extended) + int(thumb_extended)
        fist = open_count <= 1
        open_palm = open_count >= 4

        # Palm plane normal from wrist -> index MCP and wrist -> pinky MCP.
        a = tuple(pts[5][i] - wrist[i] for i in range(3))
        b = tuple(pts[17][i] - wrist[i] for i in range(3))
        normal = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
        nlen = math.sqrt(sum(v*v for v in normal)) or 1.0
        palm_normal = tuple(v/nlen for v in normal)

        # Palm centre is more stable than wrist alone for effect anchoring.
        cx = sum(pts[i][0] for i in (0, 5, 9, 13, 17)) / 5.0
        cy = sum(pts[i][1] for i in (0, 5, 9, 13, 17)) / 5.0
        hist = self.history.setdefault(hand_id, deque(maxlen=self.history_size))
        hist.append((now, cx, cy))
        speed = dx = dy = circularity = 0.0
        if len(hist) >= 6:
            t0, x0, y0 = hist[0]
            t1, x1, y1 = hist[-1]
            dt = max(t1-t0, 1e-3)
            dx, dy = x1-x0, y1-y0
            speed = math.hypot(dx, dy) / dt
            path = sum(math.hypot(hist[i][1]-hist[i-1][1], hist[i][2]-hist[i-1][2]) for i in range(1, len(hist)))
            chord = math.hypot(dx, dy)
            circularity = path / max(chord, 0.025)
        return {"open": open_palm, "fist": fist, "count": open_count,
                "index_middle": extended[0] and extended[1] and not extended[2] and not extended[3],
                "normal": palm_normal, "x": cx, "y": cy, "dx": dx, "dy": dy,
                "speed": speed, "circle": circularity, "held": len(hist) >= 12 and speed < 0.10}

    def update(self, hand_id, landmarks, now):
        f = self._features(hand_id, landmarks, now)
        candidates = []
        speed = f["speed"]
        if f["fist"] and f["dy"] > 0.20 and speed > 0.45:
            candidates.append(("earth", "Grounded Fist Punch", min(0.99, 0.68 + speed*0.25)))
        if f["open"] and f["dy"] > 0.22 and speed > 0.55:
            candidates.append(("earth", "Downward Palm Slam", min(0.96, 0.62 + speed*0.22)))
        if f["open"] and f["held"]:
            candidates.append(("earth", "Rock-Levitation Hold", 0.70))
        if f["open"] and f["circle"] > 1.55 and speed > 0.12:
            candidates.append(("water", "Spiral Pull", min(0.96, 0.62 + (f["circle"]-1.5)*0.16)))
            candidates.append(("air", "Circular Palm Redirection", min(0.93, 0.60 + (f["circle"]-1.5)*0.14)))
        if f["open"] and f["dy"] < -0.22 and speed > 0.30:
            candidates.append(("water", "Mist Lift", min(0.92, 0.60 + speed*0.18)))
        if f["index_middle"] and speed > 0.55:
            candidates.append(("fire", "Finger-Flick Spark", min(0.96, 0.64 + speed*0.22)))
        if f["open"] and speed > 0.85 and f["circle"] < 1.35:
            candidates.append(("fire", "Palm Thrust / Whip Arc", min(0.94, 0.60 + speed*0.18)))
        if f["open"] and abs(f["dx"]) > 0.24 and speed > 0.55:
            candidates.append(("air", "Evasive Arc", min(0.90, 0.58 + speed*0.18)))

        best = max(candidates, key=lambda item: item[2]) if candidates else None
        if best and best[2] >= 0.68:
            key = best[:2]
            if key == self.pending:
                self.pending_frames += 1
            else:
                self.pending, self.pending_frames = key, 1
            if self.pending_frames >= 2 and now-self.last_event >= self.cooldown:
                self.last_event = now
                self.last_move = best[1]
                self.last_confidence = best[2]
                return best[0], best[1], best[2], f
        else:
            self.pending, self.pending_frames = None, 0
        return None, self.last_move, self.last_confidence, f

    def reset(self):
        self.history.clear()
        self.pending = None
        self.pending_frames = 0
        self.last_move = "Ready"
        self.last_confidence = 0.0


# ---------------------------------------------------------------------
# SMALL PROCEDURAL GEOMETRY HELPERS
# ---------------------------------------------------------------------

def make_sphere(parent, name, color, scale=0.08, segments=8, rings=6):
    """Create a low-poly UV sphere using Panda3D geometry."""
    fmt = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData(name, fmt, Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    colors = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    for j in range(rings + 1):
        theta = math.pi * j / rings
        st, ct = math.sin(theta), math.cos(theta)
        for i in range(segments + 1):
            phi = 2.0 * math.pi * i / segments
            n = Vec3(st * math.cos(phi), st * math.sin(phi), ct)
            vertex.addData3(n.x, n.y, n.z)
            normal.addData3(n.x, n.y, n.z)
            colors.addData4(*color)

    row = segments + 1
    for j in range(rings):
        for i in range(segments):
            a = j * row + i
            b = a + row
            tris.addVertices(a, b, a + 1)
            tris.addVertices(a + 1, b, b + 1)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    path = parent.attachNewNode(node)
    path.setScale(scale)
    path.setTwoSided(True)
    path.setLightOff(1)
    path.setTransparency(TransparencyAttrib.MAlpha)
    return path


def make_ring(parent, name, color, radius=0.8, thickness=2.5, segments=72):
    """Create a smooth circular line in the camera-facing XZ plane."""
    lines = LineSegs(name)
    lines.setThickness(thickness)
    lines.setColor(*color)
    for i in range(segments + 1):
        angle = math.tau * i / segments
        point = Point3(math.cos(angle) * radius, 0,
                       math.sin(angle) * radius)
        if i == 0:
            lines.moveTo(point)
        else:
            lines.drawTo(point)
    path = parent.attachNewNode(lines.create())
    path.setLightOff(1)
    path.setTransparency(TransparencyAttrib.MAlpha)
    return path


# ---------------------------------------------------------------------
# PER-HAND ELEMENTAL EFFECT
# ---------------------------------------------------------------------

class HandEffect:
    """Hand-driven elemental VFX with distinct, directional choreography."""

    def __init__(self, parent, hand_id):
        self.root = parent.attachNewNode(f"hand-effect-{hand_id}")
        self.hand_id = hand_id
        self.rings = []
        self.particles = []
        self.rocks = []
        self.element = None
        self.created = time.perf_counter()
        self.heading = 0.0
        self.intensity = 0.0

        rng = random.Random(1000 + hand_id)
        self.core = make_sphere(
            self.root, "element-core", (0.72, 0.92, 1.0, 0.22),
            0.28, 16, 10
        )
        self.core.setTransparency(TransparencyAttrib.MAlpha)
        self.halo = make_sphere(
            self.root, "element-halo", (0.45, 0.78, 1.0, 0.10),
            0.48, 12, 8
        )
        self.halo.setTransparency(TransparencyAttrib.MAlpha)

        # Particles have stable seeds; only transforms change per frame.
        for i in range(64):
            self.particles.append({
                "phase": rng.random() * math.tau,
                "radius": rng.uniform(0.38, 1.35),
                "height": rng.uniform(-0.9, 0.9),
                "speed": rng.uniform(0.65, 1.45),
                "size": rng.uniform(0.018, 0.055),
                "node": make_sphere(
                    self.root, f"particle-{i}",
                    (0.75, 0.9, 1.0, 0.9), 0.04, 7, 5
                ),
            })

        for i in range(10):
            size = rng.uniform(0.075, 0.17)
            self.rocks.append({
                "phase": rng.random() * math.tau,
                "radius": rng.uniform(0.72, 1.5),
                "size": size,
                "spin": rng.uniform(-90, 90),
                "node": make_sphere(
                    self.root, f"rock-{i}",
                    (0.55, 0.42, 0.25, 1.0), size, 7, 5
                ),
            })

        self.set_element("air")

    def set_element(self, element):
        if element == self.element:
            return
        self.element = element
        for ring in self.rings:
            ring.removeNode()
        self.rings.clear()

        # A restrained multi-layer palette: bright edge + softer inner energy.
        ring_colors = {
            "air":   [(0.66, 0.91, 1.0, 0.72), (0.88, 0.97, 1.0, 0.42)],
            "water": [(0.08, 0.52, 1.0, 0.82), (0.38, 0.86, 1.0, 0.52)],
            "fire":  [(1.0, 0.24, 0.035, 0.88), (1.0, 0.68, 0.12, 0.58)],
            "earth": [(0.38, 0.68, 0.30, 0.90), (0.82, 0.66, 0.32, 0.50)],
        }
        colors = ring_colors[element]
        for i in range(4):
            radius = 0.48 + i * 0.29
            ring = make_ring(
                self.root, f"{element}-ring-{i}",
                colors[i % 2], radius,
                1.8 if i % 2 == 0 else 1.1, 96
            )
            self.rings.append(ring)

        for i, item in enumerate(self.particles):
            if element == "fire":
                tint = (1.0, 0.20 + (i % 6) * 0.105, 0.025, 0.96)
            elif element == "water":
                tint = (0.12, 0.52 + (i % 5) * 0.095, 1.0, 0.94)
            elif element == "earth":
                tint = (0.30 + (i % 4) * 0.07, 0.48 + (i % 5) * 0.065, 0.22, 0.98)
            else:
                tint = (0.60 + (i % 4) * 0.08, 0.86, 1.0, 0.90)
            item["node"].setColorScale(*tint)

        core_colors = {
            "air": (0.70, 0.91, 1.0, 0.18),
            "water": (0.08, 0.58, 1.0, 0.24),
            "fire": (1.0, 0.28, 0.035, 0.25),
            "earth": (0.48, 0.68, 0.30, 0.25),
        }
        halo_colors = {
            "air": (0.55, 0.84, 1.0, 0.08),
            "water": (0.10, 0.50, 1.0, 0.10),
            "fire": (1.0, 0.20, 0.025, 0.10),
            "earth": (0.40, 0.58, 0.25, 0.10),
        }
        self.core.setColorScale(*core_colors[element])
        self.halo.setColorScale(*halo_colors[element])
        for item in self.rocks:
            item["node"].show() if element == "earth" else item["node"].hide()

    def update(self, now, hand, element):
        self.set_element(element)
        self.root.setPos(hand.x, 0, hand.z)

        # Velocity controls orientation and intensity; exponential response
        # prevents abrupt jumps when tracking briefly jitters.
        target_heading = math.degrees(math.atan2(hand.vz, hand.vx)) if hand.speed > 12 else self.heading
        angle_delta = (target_heading - self.heading + 180.0) % 360.0 - 180.0
        self.heading += angle_delta * 0.18
        gesture_boost = 0.82 if hand.confidence >= 0.68 else 0.0
        target_intensity = max(min(hand.speed / 1050.0, 1.0), gesture_boost)
        self.intensity += (target_intensity - self.intensity) * 0.14
        strength = self.intensity
        pulse = 1.0 + 0.07 * math.sin(now * 4.2 + self.hand_id)

        # Rotate the whole effect into the direction of the hand's travel.
        self.root.setH(-self.heading * 0.42)
        self.core.setScale(0.90 + 0.22 * pulse + strength * 0.18)
        self.halo.setScale(0.92 + 0.12 * math.sin(now * 2.7) + strength * 0.32)

        for i, ring in enumerate(self.rings):
            sign = 1 if i % 2 == 0 else -1
            rate = (26 + i * 13) * sign
            if element == "water":
                rate *= 0.72
            elif element == "fire":
                rate *= 1.35
            elif element == "earth":
                rate *= 0.48
            ring.setH(now * rate + i * 31)
            ring.setP(12 * math.sin(now * 1.1 + i * 0.8))
            ring.setR(18 * math.cos(now * 0.9 + i * 0.65))
            ring.setScale(pulse * (0.94 + strength * 0.30 + 0.035 * math.sin(now * 2 + i)))

        # Element-specific choreography. The same tracked hand produces
        # four genuinely different motion fields rather than identical orbits.
        for i, item in enumerate(self.particles):
            phase = item["phase"] + now * item["speed"] * (1.0 + strength * 2.8)
            radius = item["radius"] * (0.86 + strength * 0.36)
            h = item["height"]

            if element == "air":
                # Expanding corkscrew stream with a strong directional sweep.
                t = phase + i * 0.13
                x = math.cos(t) * radius * (0.72 + strength * 0.30)
                z = math.sin(t * 1.25 + h) * radius * 0.66 + math.sin(now * 2.4 + i) * 0.12
                y = math.sin(t * 1.8) * 0.62
            elif element == "water":
                # Sinuous orbital current: broad horizontal loop plus vertical curl.
                t = phase * 0.78 + h * 1.7
                x = math.cos(t) * radius * 1.05
                z = math.sin(t * 1.35) * radius * 0.72 + math.sin(phase * 0.45) * 0.18
                y = math.sin(t * 1.7) * 0.32
            elif element == "fire":
                # Fast rising tongues, narrowing at the base and fanning outward.
                life = (now * (0.78 + item["speed"] * 0.30) + i * 0.117) % 1.55
                envelope = math.sin((life / 1.55) * math.pi)
                x = math.sin(phase * 1.65) * (0.12 + envelope * (0.38 + strength * 0.32))
                z = -0.62 + life * 0.88
                y = math.cos(phase * 1.2) * (0.12 + envelope * 0.22)
            else:
                # Earth: heavy debris on staggered elliptical paths with lift.
                t = phase * 0.42 + item["phase"]
                x = math.cos(t) * radius * 1.12
                z = math.sin(t) * radius * 0.58 + 0.10 * math.sin(now * 1.4 + i)
                y = math.sin(t * 0.8) * 0.48

            item["node"].setPos(x, y, z)
            size_pulse = 1.0 + 0.18 * math.sin(now * 5.0 + i * 0.7)
            item["node"].setScale(item["size"] * size_pulse * (1.0 + strength * 0.55))

        for i, item in enumerate(self.rocks):
            if element != "earth":
                continue
            phase = item["phase"] + now * (0.34 + strength * 0.55)
            radius = item["radius"] * (1.0 + strength * 0.25)
            node = item["node"]
            node.setPos(
                math.cos(phase) * radius,
                math.sin(phase * 1.4) * 0.62,
                math.sin(phase) * radius * 0.68 + 0.16 * math.sin(now * 1.8 + i),
            )
            node.setH(now * item["spin"])
            node.setP(now * item["spin"] * 0.63)
            node.setR(now * item["spin"] * 0.37)
            node.setScale(item["size"] * (1.0 + strength * 0.22))


# ---------------------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------------------

class Avatar3D(ShowBase):
    def __init__(self):
        super().__init__()
        self.disableMouse()
        self.setBackgroundColor(0.015, 0.02, 0.035, 1)

        props = WindowProperties()
        props.setSize(CAMERA_WIDTH, CAMERA_HEIGHT)
        props.setTitle("Avatar 3D — Live Elemental Bending")
        self.win.requestProperties(props)

        self.element = "air"
        self.started = time.perf_counter()
        self.last_frame_time = self.started
        self.previous = {}
        self.smoothed = {}
        self.effects = {}
        self.latest_hands = []
        self.frame_count = 0
        self.classifier = GestureClassifier()
        self.auto_gestures = True
        self.active_move = "Show a bending gesture"
        self.active_confidence = 0.0
        self.motion_trails = {}
        self.bimanual_last_event = 0.0
        self.webcam = cv2.VideoCapture(CAMERA_INDEX)
        if not self.webcam.isOpened():
            raise RuntimeError(
                f"Cannot open webcam index {CAMERA_INDEX}. "
                "Close other apps using the camera and try again."
            )
        self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Ask AVFoundation/camera drivers for automatic exposure and white balance
        # where supported; unsupported properties are harmlessly ignored.
        self.webcam.set(cv2.CAP_PROP_AUTO_WB, 1)
        self.webcam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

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

        self.accept("1", self.set_element, ["air"])
        self.accept("2", self.set_element, ["water"])
        self.accept("3", self.set_element, ["fire"])
        self.accept("4", self.set_element, ["earth"])
        self.accept("escape", self.user_exit)
        self.accept("q", self.user_exit)
        self.accept("g", self.toggle_gestures)
        self.accept("r", self.reset_motion)

        self.taskMgr.add(self.update_frame, "avatar-update")
        print("\nAVATAR 3D READY")
        print("1 AIR | 2 WATER | 3 FIRE | 4 EARTH | G AUTO GESTURES | R RESET TRAILS | Q QUIT")

    def _setup_webcam_background(self):
        self.webcam_texture = Texture("live-webcam")
        self.webcam_texture.setup2dTexture(
            CAMERA_WIDTH, CAMERA_HEIGHT,
            Texture.T_unsigned_byte, Texture.F_rgba
        )
        self.webcam_texture.setMinfilter(Texture.FT_linear)
        self.webcam_texture.setMagfilter(Texture.FT_linear)

        maker = CardMaker("webcam-background")
        aspect = CAMERA_WIDTH / CAMERA_HEIGHT
        maker.setFrame(-aspect, aspect, -1, 1)
        self.webcam_card = self.render2d.attachNewNode(maker.generate())
        self.webcam_card.setTexture(self.webcam_texture)
        self.webcam_card.setBin("background", 0)
        self.webcam_card.setDepthWrite(False)
        self.webcam_card.setDepthTest(False)
        self.webcam_card.setLightOff(1)
        # OpenCV's image origin is top-left; flip the card's V coordinate.
        self.webcam_card.setTexScale(TextureStage.getDefault(), 1, -1)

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

    def set_element(self, element):
        self.element = element
        self.auto_gestures = False
        self.active_move = f"Manual {element.title()} bending"
        print(f"[AVATAR 3D] {element.upper()} BENDING ACTIVATED (manual mode)")
        for effect in self.effects.values():
            effect.set_element(element)

    def _read_and_track(self):
        ok, frame = self.webcam.read()
        if not ok:
            return None, []

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hand_tracker.process(rgb)

        detected = []
        self.latest_features = []
        active = set()
        now = time.perf_counter()

        if results.multi_hand_landmarks:
            for hand_id, landmarks in enumerate(results.multi_hand_landmarks):
                palm_ids = (0, 5, 9, 13, 17)
                px = float(np.mean([landmarks.landmark[i].x for i in palm_ids]))
                py = float(np.mean([landmarks.landmark[i].y for i in palm_ids]))
                raw_x, raw_y = px * w, py * h

                if hand_id not in self.smoothed:
                    sx, sy = raw_x, raw_y
                else:
                    ox, oy = self.smoothed[hand_id]
                    sx = ox * (1 - SMOOTHING) + raw_x * SMOOTHING
                    sy = oy * (1 - SMOOTHING) + raw_y * SMOOTHING
                self.smoothed[hand_id] = (sx, sy)
                active.add(hand_id)

                if hand_id in self.previous:
                    old_x, old_y, old_t = self.previous[hand_id]
                    dt = max(now - old_t, 0.001)
                    vx_px = (sx - old_x) / dt
                    vy_px = (sy - old_y) / dt
                    speed = min(math.hypot(vx_px, vy_px), MAX_HAND_SPEED)
                else:
                    vx_px = vy_px = speed = 0.0
                self.previous[hand_id] = (sx, sy, now)

                # Convert mirrored webcam pixel coordinates to Panda X/Z.
                aspect = w / h
                world_width = WORLD_HEIGHT * aspect
                world_x = (sx / w - 0.5) * world_width
                world_z = (0.5 - sy / h) * WORLD_HEIGHT
                vx_world = vx_px / w * world_width
                vz_world = -vy_px / h * WORLD_HEIGHT

                gesture_element, move_name, confidence, features = self.classifier.update(
                    hand_id, landmarks, now
                )
                self.latest_features.append(features)
                if self.auto_gestures and gesture_element:
                    self.element = gesture_element
                    self.active_move = move_name
                    self.active_confidence = confidence
                elif not self.active_move or self.active_move == "Show a bending gesture":
                    self.active_move = "Tracking hands"
                detected.append(HandState(
                    hand_id, world_x, world_z,
                    vx_world, vz_world, speed, move_name, confidence
                ))
                trail = self.motion_trails.setdefault(hand_id, deque(maxlen=28))
                trail.append((int(sx), int(sy)))

                # Draw a temporal motion trail before the hand skeleton.
                if len(trail) > 2:
                    pts2 = np.asarray(trail, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts2], False, (210, 235, 255), 2, cv2.LINE_AA)

                # Draw hand landmarks and connections.
                self.mp_draw.draw_landmarks(
                    frame, landmarks, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_styles.get_default_hand_landmarks_style(),
                    self.mp_styles.get_default_hand_connections_style(),
                )

        for old_id in list(self.previous):
            if old_id not in active:
                self.previous.pop(old_id, None)
                self.smoothed.pop(old_id, None)
                self.motion_trails.pop(old_id, None)
                self.classifier.history.pop(old_id, None)

        # Two-hand choreography: use both tracked palm trajectories together.
        if len(self.latest_features) >= 2:
            left, right = sorted(self.latest_features[:2], key=lambda f: f["x"])
            both_open = left["open"] and right["open"]
            close_pair = abs(right["x"] - left["x"]) < 0.58
            inward_circles = (
                both_open and close_pair
                and left["circle"] > 1.35 and right["circle"] > 1.35
                and left["speed"] > 0.10 and right["speed"] > 0.10
            )
            synchronized_lift = (
                both_open and left["dy"] < -0.12 and right["dy"] < -0.12
                and left["speed"] > 0.14 and right["speed"] > 0.14
            )
            outward_push = (
                both_open and left["dx"] < -0.10 and right["dx"] > 0.10
                and left["speed"] > 0.15 and right["speed"] > 0.15
            )
            if now - self.bimanual_last_event > 1.25:
                if inward_circles:
                    self.element = "water"
                    self.active_move = "Two-Hand Spiral Pull"
                    self.active_confidence = 0.86
                    self.bimanual_last_event = now
                elif synchronized_lift:
                    self.element = "air"
                    self.active_move = "Two-Hand Upward Gust"
                    self.active_confidence = 0.84
                    self.bimanual_last_event = now
                elif outward_push:
                    self.element = "earth"
                    self.active_move = "Two-Hand Stone-Wall Push"
                    self.active_confidence = 0.82
                    self.bimanual_last_event = now

        return frame, detected

    def _update_webcam_texture(self, frame):
        # Compact camera-space HUD: readable without obscuring the performer.
        h0, w0 = frame.shape[:2]
        hud_color = {"air": (245, 225, 170), "water": (220, 150, 55),
                     "fire": (45, 105, 235), "earth": (90, 155, 85)}.get(self.element, (235, 235, 235))
        cv2.rectangle(frame, (18, 18), (min(w0-18, 540), 118), (18, 22, 30), -1)
        cv2.rectangle(frame, (18, 18), (min(w0-18, 540), 118), hud_color, 2)
        cv2.putText(frame, f"ELEMENT  {self.element.upper()}", (34, 52),
                    cv2.FONT_HERSHEY_DUPLEX, 0.72, hud_color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"MOVE  {self.active_move[:34]}", (34, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
        status = "AUTO GESTURES ON" if self.auto_gestures else "MANUAL ELEMENT MODE"
        cv2.putText(frame, f"{status}  |  G toggle  R reset  Q quit", (34, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 200, 210), 1, cv2.LINE_AA)
        if self.active_confidence > 0:
            cv2.putText(frame, f"{self.active_confidence:.0%}", (w0-95, 52),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, hud_color, 2, cv2.LINE_AA)
        # OpenCV supplies BGR frames. Convert explicitly to RGBA for Panda3D.
        # The alpha channel avoids ambiguous 3-channel texture upload behavior.
        # VideoCapture returns BGR; Panda3D F_rgba expects RGBA byte order.
        # Do not upload BGR/RGB bytes into an RGBA texture: that causes channel shifts.
        rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        # Tiny saturation lift compensates for the flat webcam preview without
        # changing hue or applying aggressive contrast/white-balance filters.
        rgb = rgba[:, :, :3]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * 1.06, 0, 255).astype(np.uint8)
        rgba[:, :, :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        h, w = rgba.shape[:2]
        if (w, h) != (CAMERA_WIDTH, CAMERA_HEIGHT):
            rgba = cv2.resize(rgba, (CAMERA_WIDTH, CAMERA_HEIGHT),
                              interpolation=cv2.INTER_LINEAR)
        self.webcam_texture.setRamImage(
            np.ascontiguousarray(rgba).tobytes()
        )

    def update_frame(self, task):
        frame, hands = self._read_and_track()
        if frame is None:
            print("[CAMERA] Frame capture failed.")
            return Task.cont

        self._update_webcam_texture(frame)
        now = time.perf_counter() - self.started
        active_ids = set()

        for hand in hands:
            active_ids.add(hand.hand_id)
            if hand.hand_id not in self.effects:
                self.effects[hand.hand_id] = HandEffect(
                    self.vfx_root, hand.hand_id
                )
            self.effects[hand.hand_id].update(now, hand, self.element)

        for old_id in list(self.effects):
            if old_id not in active_ids:
                self.effects[old_id].root.removeNode()
                del self.effects[old_id]

        self.frame_count += 1
        if self.frame_count % 120 == 0:
            print(
                f"[RUNNING] element={self.element.upper()} "
                f"hands={len(hands)}"
            )
        return Task.cont

    def toggle_gestures(self):
        self.auto_gestures = not self.auto_gestures
        self.active_move = "Gesture recognition enabled" if self.auto_gestures else "Manual element selection"
        print(f"[GESTURES] {'ON' if self.auto_gestures else 'OFF'}")

    def reset_motion(self):
        self.motion_trails.clear()
        self.classifier.reset()
        self.bimanual_last_event = 0.0
        self.active_move = "Motion history reset"
        self.active_confidence = 0.0
        print("[GESTURES] Motion trails and classifier history reset")

    def user_exit(self):
        self.taskMgr.stop()

    def destroy(self):
        try:
            if hasattr(self, "webcam") and self.webcam:
                self.webcam.release()
            if hasattr(self, "hand_tracker"):
                self.hand_tracker.close()
        finally:
            super().destroy()


if __name__ == "__main__":
    app = Avatar3D()
    try:
        app.run()
    finally:
        app.destroy()
