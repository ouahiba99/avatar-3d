"""Procedural air crescents and restrained motes."""

import math

import numpy as np

from element_particles import ElementParticleLayer
from effect_common import RIBBON_SAMPLES, RibbonMesh


class AirEffect:
    def __init__(self, parent, particles, hand_id):
        self.particles = particles
        self.ribbons = [
            RibbonMesh(parent, f"air-crescent-{hand_id}-{i}",
                       width=0.075, style=1)
            for i in range(3)
        ]
        self.shockwave = RibbonMesh(
            parent, f"air-shockwave-{hand_id}", width=0.12, style=1)
        self.shockwave_age = -1.0
        self.shockwave_center = np.zeros(2, dtype=np.float32)
        self.active = False
        self.dust = ElementParticleLayer(
            parent, f"air-dust-{hand_id}", (0.68, 0.88, 1.0, 0.34),
            pool=14, birth_rate=0.09, lifetime=0.85, size=0.08,
            launch=(0.0, 0.0, 0.3), amplitude=0.55)
        self.set_active(False)

    def set_active(self, active):
        self.active = active
        if not active:
            for ribbon in self.ribbons:
                ribbon.path.hide()
            self.shockwave.path.hide()
        self.dust.set_active(active)

    def set_tracking_present(self, present):
        self.dust.set_active(self.active and present)

    def set_quality(self, factor):
        self.dust.set_quality(factor)

    def destroy(self):
        self.dust.destroy()

    def update(self, now, dt, hand, origin, speed_factor, presence=1.0,
               vortex_scale=1.0, pair_center=None):
        speed = math.hypot(hand.vx, hand.vz)
        move_heading = math.atan2(hand.vz, hand.vx) if speed > 0.7 else 0.0
        palm_dx = float(getattr(hand, "palm_dx", 0.0))
        palm_dz = float(getattr(hand, "palm_dz", 1.0))
        palm_heading = math.atan2(palm_dz, palm_dx)
        turn_weight = min(0.82, 0.28 + speed / 14.0)
        heading = math.atan2(
            math.sin(move_heading) * turn_weight
            + math.sin(palm_heading) * (1.0 - turn_weight),
            math.cos(move_heading) * turn_weight
            + math.cos(palm_heading) * (1.0 - turn_weight))
        cs, sn = math.cos(heading), math.sin(heading)
        acceleration = math.hypot(getattr(hand, "ax", 0.0),
                                  getattr(hand, "az", 0.0))
        turbulence = min(acceleration / 55.0, 1.0)
        if hand.fist:
            pose_scale = 0.52
        elif hand.open_palm:
            pose_scale = 1.18
        elif hand.pinching:
            pose_scale = 0.84 - 0.30 * hand.charge
        else:
            pose_scale = 0.96
        vortex_scale *= pose_scale

        # Reference anchor placement:
        # - Two hands (Panel 3 Fingertip Vortex Spin): center between palms.
        # - One hand moving upward (Panel 2 Upward Gust Sweep): lift ahead of palm.
        if pair_center is not None and not hand.fist:
            anchor = origin * 0.35 + np.asarray(pair_center, dtype=np.float32) * 0.65
        else:
            anchor = origin + np.array((palm_dx * 0.22, palm_dz * 0.22), dtype=np.float32)
        if hand.vz > 1.2:
            anchor = anchor + np.array((0.0, 0.32), dtype=np.float32)
        anchor_local = anchor - origin
        self.dust.set_position((float(anchor_local[0]), float(anchor_local[1])))
        self.dust.set_velocity((hand.vx * 0.12, hand.vz * 0.12), 0.25)

        if hand.cast_event or (hand.tracked and acceleration > 70.0):
            self.shockwave_age = 0.0
            self.shockwave_center = anchor.copy()
        u = np.linspace(0.0, 1.0, RIBBON_SAMPLES)
        paths = []
        palette = (
            (0.70, 0.91, 1.0, 0.28),
            (0.52, 0.78, 1.0, 0.10),
            (0.88, 0.97, 1.0, 0.22),
        )
        for i, ribbon in enumerate(self.ribbons):
            phase = (now * (0.75 + i * 0.13)
                     * (1 if i % 2 == 0 else -1)
                     + palm_heading * 0.32)
            theta = -2.2 + u * 4.2 + phase + i * 2.05
            radius = ((0.30 + u * (0.38 + speed_factor * 0.24
                                  + turbulence * 0.14)) * vortex_scale
                      + (0.04 + turbulence * 0.06)
                      * np.sin(theta * 2.0 + now * 2.8))
            x = np.cos(theta) * radius
            z = np.sin(theta) * radius * 0.72
            # Slight upward curl when sweeping up (Panel 2)
            lift_curve = (u ** 1.4) * max(0.0, min(hand.vz * 0.14, 0.65))
            points = np.stack((anchor[0] + x * cs - z * sn,
                               anchor[1] + x * sn + z * cs + lift_curve), axis=1)
            paths.append(points)
            ribbon.update(points, origin, now, 0.55 + speed_factor * 0.4,
                          (0.66 + speed_factor * 0.34) * (0.65 + 0.35 * pose_scale),
                          palette, alpha_scale=presence)

        for i, item in enumerate(self.particles):
            node = item["node"]
            if i >= 30:
                node.hide()
                continue
            node.show()
            path = paths[i % len(paths)]
            point = path[int((i // len(paths) + 1) / 11 * (len(path) - 1))]
            node.setPos(float(point[0] - origin[0]), -0.045,
                        float(point[1] - origin[1]))
            node.setColorScale(0.72, 0.91, 1.0, 0.36 * presence)
            node.setScale(item["size"] * 0.52)

        if self.shockwave_age >= 0.0:
            self.shockwave_age += dt
            life = 0.58
            if self.shockwave_age >= life:
                self.shockwave_age = -1.0
                self.shockwave.path.hide()
            else:
                t = self.shockwave_age / life
                theta = np.linspace(0.0, math.tau, RIBBON_SAMPLES)
                radius = 0.18 + 2.2 * t
                ring = self.shockwave_center[None, :] + np.stack(
                    (np.cos(theta) * radius, np.sin(theta) * radius), axis=1)
                ring_color = (
                    (0.70, 0.91, 1.0, 0.42),
                    (0.52, 0.78, 1.0, 0.12),
                    (0.88, 0.97, 1.0, 0.38),
                )
                self.shockwave.update(
                    ring, origin, now, 0.7, 0.8, ring_color,
                    alpha_scale=(1.0 - t) * presence)
