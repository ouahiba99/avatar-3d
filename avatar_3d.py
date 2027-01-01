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
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    OrthographicLens,
    Point3,
    Texture,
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
# Keep the 1280x720 webcam texture from being rescaled to a power of two.
loadPrcFileData("", "textures-power-2 none")


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
MAX_HANDS = 2
SMOOTHING = 0.30
MAX_HAND_SPEED = 1800.0
# A detection farther than this (fraction of width) is treated as a new hand.
MATCH_DISTANCE = 0.25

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
    def __init__(self, parent, hand_id, element):
        self.root = parent.attachNewNode(f"hand-effect-{hand_id}")
        self.hand_id = hand_id
        self.rings = []
        self.particles = []
        self.rocks = []
        self.element = None

        # Stable, deterministic particle layout; animation is applied per frame.
        rng = random.Random(1000 + hand_id)
        for i in range(44):
            phase = rng.random() * math.tau
            radius = rng.uniform(0.55, 1.65)
            height = rng.uniform(-0.75, 0.75)
            size = rng.uniform(0.025, 0.075)
            self.particles.append({
                "phase": phase,
                "radius": radius,
                "height": height,
                "size": size,
                # White vertices, so the color scale gives the true color.
                "node": make_sphere(
                    self.root, f"particle-{i}", (1.0, 1.0, 1.0, 1.0), size
                ),
            })

        for i in range(8):
            size = rng.uniform(0.09, 0.20)
            self.rocks.append({
                "phase": rng.random() * math.tau,
                "radius": rng.uniform(0.8, 1.6),
                "size": size,
                "node": make_sphere(
                    self.root, f"rock-{i}",
                    (0.36, 0.48, 0.31, 1.0), size, 7, 5
                ),
            })

        self.set_element(element)

    def set_element(self, element):
        if element == self.element:
            return
        self.element = element

        for ring in self.rings:
            ring.removeNode()
        self.rings.clear()

        color = ELEMENT_COLORS[element]
        ring_count = 4 if element in ("air", "water") else 3
        for i in range(ring_count):
            radius = 0.55 + i * 0.25
            ring = make_ring(
                self.root, f"{element}-ring-{i}",
                color, radius, 1.4 + (i % 2) * 1.0
            )
            self.rings.append(ring)

        for i, item in enumerate(self.particles):
            if element == "fire":
                c = (1.0, 0.18 + (i % 5) * 0.09, 0.025, 0.92)
            elif element == "water":
                c = (0.12, 0.55 + (i % 4) * 0.10, 1.0, 0.88)
            elif element == "earth":
                c = (0.32, 0.52 + (i % 4) * 0.07, 0.25, 0.95)
            else:
                c = (0.72, 0.90, 1.0, 0.85)
            item["node"].setColorScale(*c)

        for item in self.rocks:
            if element == "earth":
                item["node"].show()
            else:
                item["node"].hide()

    def update(self, now, hand, element):
        self.set_element(element)
        self.root.setPos(hand.x, 0, hand.z)

        speed_factor = min(hand.speed / 1000.0, 1.0)
        pulse = 1.0 + 0.08 * math.sin(now * 5.0)

        # Rotating 3D rings. The small Y rotation gives the effect depth.
        for i, ring in enumerate(self.rings):
            ring.setH(now * (45 + 30 * i) * (1 if i % 2 == 0 else -1))
            ring.setP(18 * math.sin(now * 1.4 + i))
            ring.setR(22 * math.cos(now * 1.1 + i * 0.8))
            ring.setScale(pulse * (1.0 + speed_factor * 0.28))

        # Distinct motion signatures for the four elements.
        for i, item in enumerate(self.particles):
            phase = item["phase"] + now * 1.2
            radius = item["radius"] * (1.0 + speed_factor * 0.22)

            if element == "air":
                x = math.cos(phase) * radius
                z = math.sin(phase * 1.35 + item["height"]) * radius * 0.72
                y = math.sin(phase * 2.0) * 0.45
            elif element == "water":
                phase2 = phase * 0.72 + item["height"]
                x = math.cos(phase) * radius * 0.92
                z = math.sin(phase2) * radius * 0.78
                y = math.sin(phase * 1.7) * 0.25
            elif element == "fire":
                rise = (now * 0.75 + i * 0.19) % 1.8
                x = math.cos(phase * 1.4) * (0.25 + rise * 0.55)
                z = -0.45 + rise * (1.0 + speed_factor * 0.5)
                y = math.sin(phase) * 0.22
            else:  # earth: heavier, slower orbiting debris
                x = math.cos(phase * 0.48) * radius
                z = math.sin(phase * 0.48) * radius * 0.65
                y = math.sin(phase * 0.7) * 0.45

            item["node"].setPos(x, y, z)
            item["node"].setScale(item["size"] * (1.0 + speed_factor * 0.7))

        if element != "earth":
            return
        for i, item in enumerate(self.rocks):
            phase = item["phase"] + now * 0.55
            radius = item["radius"] * (1.0 + speed_factor * 0.18)
            node = item["node"]
            node.setPos(
                math.cos(phase) * radius,
                math.sin(phase * 1.7) * 0.55,
                math.sin(phase) * radius * 0.72,
            )
            node.setH(now * (35 + i * 11))
            node.setP(now * (22 + i * 7))
            node.setScale(item["size"] * (1.0 + speed_factor * 0.35))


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
        if hasattr(self.win, "requestProperties"):  # not offscreen
            self.win.requestProperties(props)

        self.element = "air"
        self.started = time.perf_counter()
        self.previous = {}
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

        self.accept("1", self.set_element, ["air"])
        self.accept("2", self.set_element, ["water"])
        self.accept("3", self.set_element, ["fire"])
        self.accept("4", self.set_element, ["earth"])
        self.accept("escape", self.user_exit)
        self.accept("q", self.user_exit)

        self.taskMgr.add(self.update_frame, "avatar-update")
        print("\nAVATAR 3D READY")
        print("1 AIR | 2 WATER | 3 FIRE | 4 EARTH | Q/ESC QUIT")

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

    def set_element(self, element):
        self.element = element
        print(f"[AVATAR 3D] {element.upper()}BENDING ACTIVATED")
        for effect in self.effects.values():
            effect.set_element(element)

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

    def _match_hand(self, x, y, used):
        """Return the ID of the nearest previous hand, or a new ID."""
        best_id, best_dist = None, CAMERA_WIDTH * MATCH_DISTANCE
        for hand_id, (old_x, old_y, _) in self.previous.items():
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

        for landmarks in results.multi_hand_landmarks or []:
            palm_ids = (0, 5, 9, 13, 17)
            px = float(np.mean([landmarks.landmark[i].x for i in palm_ids]))
            py = float(np.mean([landmarks.landmark[i].y for i in palm_ids]))
            raw_x, raw_y = px * w, py * h

            hand_id = self._match_hand(raw_x, raw_y, active)
            active.add(hand_id)

            if hand_id in self.previous:
                old_x, old_y, old_t = self.previous[hand_id]
                sx = old_x * (1 - SMOOTHING) + raw_x * SMOOTHING
                sy = old_y * (1 - SMOOTHING) + raw_y * SMOOTHING
                dt = max(now - old_t, 0.001)
                vx_px = (sx - old_x) / dt
                vy_px = (sy - old_y) / dt
                speed = min(math.hypot(vx_px, vy_px), MAX_HAND_SPEED)
            else:
                sx, sy = raw_x, raw_y
                vx_px = vy_px = speed = 0.0
            self.previous[hand_id] = (sx, sy, now)

            # Convert mirrored webcam pixel coordinates to Panda X/Z.
            world_width = WORLD_HEIGHT * w / h
            detected.append(HandState(
                hand_id,
                (sx / w - 0.5) * world_width,
                (0.5 - sy / h) * WORLD_HEIGHT,
                vx_px / w * world_width,
                -vy_px / h * WORLD_HEIGHT,
                speed,
            ))

            # Draw the hand skeleton on the camera frame.
            self.mp_draw.draw_landmarks(
                frame, landmarks, self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style(),
            )

        for old_id in list(self.previous):
            if old_id not in active:
                del self.previous[old_id]

        return frame, detected

    def _update_webcam_texture(self, frame):
        # Panda3D RAM images are BGRA, with the bottom row first.
        bgra = cv2.cvtColor(cv2.flip(frame, 0), cv2.COLOR_BGR2BGRA)
        self.webcam_texture.setRamImage(bgra.tobytes())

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
                    self.vfx_root, hand.hand_id, self.element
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

    def user_exit(self):
        self.taskMgr.stop()

    def destroy(self):
        # Closing the window can call destroy() twice, so release only once.
        try:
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
