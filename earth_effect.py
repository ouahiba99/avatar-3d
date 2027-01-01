"""Inertial solid rocks for earth bending; intentionally no glow."""

import math
import random

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    TransparencyAttrib,
    Vec3,
)

from element_particles import ElementParticleLayer
from effect_common import WATER_FLICK_SPEED


def _make_rock(parent, name, rng, scale, crystal_faces=False):
    """Build an irregular, flat-shaded icosahedral rock from generated geometry."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    vertices = np.array((
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ), dtype=np.float32)
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    vertices *= np.array((rng.uniform(0.78, 1.08),
                          rng.uniform(0.72, 1.12),
                          rng.uniform(0.78, 1.10)), dtype=np.float32)
    vertex_scale = np.array(
        [rng.uniform(0.84, 1.16) for _ in vertices], dtype=np.float32)
    vertices *= vertex_scale[:, None]
    faces = (
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    )
    stone = ((0.21, 0.145, 0.11, 1.0), (0.33, 0.27, 0.21, 1.0),
             (0.51, 0.39, 0.27, 1.0), (0.77, 0.60, 0.40, 1.0))
    fmt = GeomVertexFormat.getV3n3c4()
    data = GeomVertexData(name, fmt, Geom.UHStatic)
    writer_v = GeomVertexWriter(data, "vertex")
    writer_n = GeomVertexWriter(data, "normal")
    writer_c = GeomVertexWriter(data, "color")
    triangles = GeomTriangles(Geom.UHStatic)
    for face_id, face in enumerate(faces):
        a, b, c = (vertices[index] for index in face)
        normal = np.cross(b - a, c - a)
        normal /= max(float(np.linalg.norm(normal)), 1e-5)
        color = ((0.65, 0.71, 0.62, 1.0)
                 if crystal_faces and face_id in (2, 8, 14)
                 else stone[(face_id + rng.randrange(3)) % len(stone)])
        first = face_id * 3
        for point in (a, b, c):
            writer_v.addData3(*point)
            writer_n.addData3(*normal)
            writer_c.addData4(*color)
        triangles.addVertices(first, first + 1, first + 2)
    geom = Geom(data)
    geom.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geom)
    path = parent.attachNewNode(node)
    path.setScale(scale)
    path.setTwoSided(True)
    path.setTransparency(TransparencyAttrib.MAlpha)
    return path


class EarthEffect:
    def __init__(self, parent, hand_id):
        rng = random.Random(1000 + hand_id)
        self.rocks = []
        self.launch_time = 0.0
        self.flick_armed = True
        self.active = False
        self.tracking_present = True
        self.dust = ElementParticleLayer(
            parent, f"earth-dust-{hand_id}", (0.42, 0.36, 0.28, 0.42),
            pool=16, birth_rate=0.045, lifetime=0.48, size=0.16,
            launch=(0.0, 0.0, 0.55), amplitude=0.8,
            amplitude_spread=0.5)
        for i in range(8):
            size = rng.uniform(0.18, 0.34)
            self.rocks.append({
                "phase": rng.random() * math.tau,
                "radius": rng.uniform(0.8, 1.6),
                "size": size,
                "pos": np.zeros(2, dtype=np.float32),
                "vel": np.zeros(2, dtype=np.float32),
                "initialized": False,
                "rot": np.zeros(3, dtype=np.float32),
                "rot_vel": np.array((rng.uniform(-90, 90),
                                     rng.uniform(-70, 70),
                                     rng.uniform(-55, 55)), dtype=np.float32),
                "node": _make_rock(
                    parent, f"earth-rock-{hand_id}-{i}", rng, size,
                    crystal_faces=(i % 3 == 0)),
            })
        self.set_active(False)

    def set_active(self, active):
        self.active = active
        for rock in self.rocks:
            if active:
                rock["node"].show()
                rock["initialized"] = False
            else:
                rock["node"].hide()
        if active:
            self.launch_time = 0.0
            self.flick_armed = True
        self.dust.set_active(False)

    def set_tracking_present(self, present):
        self.tracking_present = present
        self.dust.set_active(self.active and present and self.launch_time > 0.0)

    def set_quality(self, factor):
        self.dust.set_quality(factor)

    def destroy(self):
        self.dust.destroy()

    def update(self, now, dt, hand, speed_factor, still_time, presence=1.0,
               pair_scale=1.0):
        speed = math.hypot(hand.vx, hand.vz)
        acceleration = math.hypot(getattr(hand, "ax", 0.0),
                                  getattr(hand, "az", 0.0))
        if speed < 2.0:
            self.flick_armed = True
        should_launch = hand.cast_event or speed >= WATER_FLICK_SPEED
        if (getattr(hand, "tracked", True)
                and should_launch and self.flick_armed):
            direction = np.array((hand.vx, hand.vz), dtype=np.float32)
            if hand.cast_event and speed < 0.8:
                direction = np.array((hand.cast_dx, hand.cast_dz),
                                     dtype=np.float32)
            direction /= max(float(np.linalg.norm(direction)), 1e-5)
            launch_speed = min(14.0, max(
                6.0, speed * 0.48 + min(acceleration * 0.025, 3.5)
                + hand.cast_strength * 3.0))
            for rock in self.rocks:
                rock["vel"] = direction * launch_speed
                rock["vel"] *= 0.92 + 0.12 * math.sin(rock["phase"] * 7.0)
            self.launch_time = 0.62
            self.flick_armed = False
            self.dust.set_active(self.active and self.tracking_present)

        self.launch_time = max(0.0, self.launch_time - dt)
        if self.launch_time <= 0.0:
            self.dust.set_active(False)
        else:
            self.dust.set_position((0.0, 0.0))
            direction = np.array((hand.vx, hand.vz), dtype=np.float32)
            self.dust.set_velocity((direction[0] * 0.25, 0.45), 0.45)
        lift = 0.18 + min(still_time, 0.8) * 0.48
        orbit_rate = 0.48 + speed_factor * 0.20
        if hand.fist:
            formation_scale = 0.62
        elif hand.open_palm:
            formation_scale = 1.25
        elif hand.pinching:
            formation_scale = 0.82 - hand.charge * 0.22
        else:
            formation_scale = 1.0
        formation_scale *= pair_scale
        for i, rock in enumerate(self.rocks):
            phase = (rock["phase"] + now * orbit_rate
                     + getattr(hand, "rotation", 0.0) * 0.22)
            target = np.array((math.cos(phase) * rock["radius"]
                               * formation_scale,
                               lift + math.sin(phase) * rock["radius"]
                               * 0.58 * formation_scale),
                              dtype=np.float32)
            if not rock["initialized"]:
                rock["pos"] = target.copy()
                rock["vel"].fill(0.0)
                rock["initialized"] = True
            elif self.launch_time > 0.0:
                rock["pos"] += rock["vel"] * dt
                rock["vel"][1] -= 2.6 * dt
                rock["vel"] *= math.exp(-0.28 * dt)
            else:
                acceleration = ((target - rock["pos"]) * 34.0
                                - rock["vel"] * 10.5)
                rock["vel"] += acceleration * dt
                rock["pos"] += rock["vel"] * dt
            node = rock["node"]
            node.setPos(float(rock["pos"][0]),
                        math.sin(phase * 1.6 + i) * 0.34,
                        float(rock["pos"][1]))
            rock["rot_vel"] *= math.exp(-0.22 * dt)
            rock["rot"] += rock["rot_vel"] * dt
            node.setH(float(rock["rot"][0]))
            node.setP(float(rock["rot"][1]))
            node.setR(float(rock["rot"][2]))
            node.setScale(rock["size"] * (1.0 + speed_factor * 0.2)
                          * (0.75 + 0.25 * presence))
            node.setColorScale(1.0, 1.0, 1.0, presence)
