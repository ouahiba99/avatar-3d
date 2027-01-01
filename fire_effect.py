"""Layered directional fire tongues, embers, and short-lived smoke."""

import math

import numpy as np

from element_particles import ElementParticleLayer
from effect_common import RIBBON_SAMPLES, RibbonMesh, make_sphere


class FireEffect:
    def __init__(self, parent, particles, hand_id):
        self.particles = particles
        self.ribbons = [
            RibbonMesh(parent, f"fire-tongue-{hand_id}-{i}",
                       width=0.39 - 0.085 * i, style=2)
            for i in range(3)
        ]
        self.charge_core = make_sphere(
            parent, f"fire-charge-core-{hand_id}",
            (1.0, 1.0, 1.0, 1.0), 0.1, 12, 8)
        self.charge_orbit = RibbonMesh(
            parent, f"fire-charge-orbit-{hand_id}", width=0.115, style=2)
        self.charge_core.hide()
        self.embers = ElementParticleLayer(
            parent, f"fire-embers-{hand_id}", (1.0, 0.38, 0.06, 0.9),
            pool=24, birth_rate=0.035, lifetime=0.72, size=0.14,
            launch=(0.0, 0.0, 1.0), amplitude=0.45)
        self.smoke = ElementParticleLayer(
            parent, f"fire-smoke-{hand_id}", (0.22, 0.24, 0.29, 0.24),
            pool=12, birth_rate=0.11, lifetime=1.1, size=0.30,
            launch=(0.0, 0.0, 0.65), amplitude=0.18,
            amplitude_spread=0.12)
        self.active = False
        self.burst = 0.0
        self.cast_flash = 0.0
        self.seed_phase = (hand_id * 1.618) % math.tau
        self.set_active(False)

    def set_active(self, active):
        self.active = active
        if not active:
            for ribbon in self.ribbons:
                ribbon.path.hide()
            self.charge_core.hide()
            self.charge_orbit.path.hide()
        self.embers.set_active(active)
        self.smoke.set_active(active)

    def set_tracking_present(self, present):
        emitting = self.active and present
        self.embers.set_active(emitting)
        self.smoke.set_active(emitting)

    def set_quality(self, factor):
        self.embers.set_quality(factor)
        self.smoke.set_quality(factor)

    def destroy(self):
        self.embers.destroy()
        self.smoke.destroy()

    def update(self, now, dt, hand, origin, speed_factor, presence=1.0,
               pair_scale=1.0):
        speed = math.hypot(hand.vx, hand.vz)
        acceleration = math.hypot(getattr(hand, "ax", 0.0),
                                  getattr(hand, "az", 0.0))
        burst_target = min(max((acceleration - 10.0) / 65.0, 0.0), 1.0)
        self.burst += (burst_target - self.burst) * (1.0 - math.exp(-5.0 * dt))
        if hand.cast_event:
            self.burst = max(self.burst, 0.65 + 0.35 * hand.cast_strength)
            self.cast_flash = 1.0
        else:
            self.cast_flash *= math.exp(-4.5 * dt)
        pulse = 0.82 + 0.18 * math.sin(now * 6.2 + self.seed_phase)
        velocity_direction = np.array((hand.vx, hand.vz), dtype=np.float32)
        velocity_direction /= max(float(np.linalg.norm(velocity_direction)), 1e-5)
        rotation = getattr(hand, "rotation", 0.0)
        palm_direction = np.array((math.sin(rotation), math.cos(rotation)),
                                  dtype=np.float32)
        velocity_weight = min(0.9, max(0.0, speed / 8.0))
        if hand.cast_event and speed < 0.8:
            direction = np.array((hand.cast_dx, hand.cast_dz),
                                 dtype=np.float32)
        else:
            direction = (velocity_direction * velocity_weight
                         + palm_direction * (1.0 - velocity_weight))
        direction /= max(float(np.linalg.norm(direction)), 1e-5)
        side = np.array((-direction[1], direction[0]), dtype=np.float32)
        self.embers.set_position((0.0, 0.0))
        self.smoke.set_position((0.0, 0.0))
        self.embers.set_velocity((direction[0] * 1.8, direction[1] * 1.8), 1.2)
        self.smoke.set_velocity((side[0] * 0.15, 0.65), 0.65)
        u = np.linspace(0.0, 1.0, RIBBON_SAMPLES)
        length = 1.18 + speed_factor * 1.05 + pulse * 0.28
        length += self.burst * 1.4 + min(speed * 0.055, 1.1)
        length *= 0.78 + 0.22 * pair_scale
        palettes = (
            ((0.56, 0.075, 0.045, 0.82), (0.85, 0.14, 0.08, 0.42),
             (0.74, 0.21, 0.08, 0.68)),
            ((0.85, 0.13, 0.05, 0.84), (1.0, 0.36, 0.08, 0.60),
             (1.0, 0.55, 0.15, 0.82)),
            ((1.0, 0.48, 0.15, 0.92), (1.0, 0.82, 0.42, 0.90),
             (1.0, 0.94, 0.69, 0.95)),
        )
        for i, ribbon in enumerate(self.ribbons):
            phase = self.seed_phase + i * 2.1
            sway = np.sin(u * (8.0 + i) - now * (9.0 + i * 1.7) + phase)
            lane = (i - 1) * 0.11
            split_at = 0.48 + 0.13 * math.sin(now * 2.8 + phase)
            split = np.clip((u - split_at) / 0.24, 0.0, 1.0) ** 1.2
            branch = (1.0 if i % 2 else -1.0) * split * (0.12 + 0.12 * self.burst)
            spread = side[None, :] * (
                lane * (0.2 + u[:, None]) + branch[:, None]
                + sway[:, None] * (0.025 + (0.12 + self.burst * 0.07)
                                   * u[:, None]))
            points = (origin[None, :]
                      + direction[None, :] * (u * length)[:, None]
                      + spread)
            ribbon.update(points, origin, now, 0.65 + speed_factor * 0.35,
                          (0.72 + speed_factor * 0.42 + self.burst * 0.3)
                          * pulse, palettes[i], alpha_scale=presence)

        # Rising embers lead the flame; the trailing pool becomes short-lived smoke.
        for i, item in enumerate(self.particles):
            node = item["node"]
            phase = item["phase"]
            if i < 30:
                t = (now * (0.75 + (i % 5) * 0.035)
                     + phase / math.tau) % 1.0
                lane = ((i % 7) - 3) * 0.045
                sway = math.sin(now * 7.0 + phase + t * 8.0) * (0.04 + 0.16 * t)
                p = origin + direction * (t * length)
                p += side * (lane + sway)
                node.setPos(float(p[0] - origin[0]), -0.05,
                            float(p[1] - origin[1]))
                node.setColorScale(1.0, 0.18 + 0.54 * (1 - t),
                                   0.018 + 0.07 * t,
                                   presence * 0.92 * (1 - 0.25 * t))
                node.setScale(item["size"] * (0.72 + (1 - t) * 0.5))
            else:
                t = (now * 0.62 + phase / math.tau) % 1.0
                drift = math.sin(now * 1.7 + phase) * (0.08 + t * 0.20)
                p = origin + direction * (0.18 + t * 1.45) + side * drift
                alpha = presence * 0.26 * (1.0 - t)
                node.setPos(float(p[0] - origin[0]), -0.02,
                            float(p[1] - origin[1]))
                node.setColorScale(0.17, 0.19, 0.22, alpha)
                node.setScale(item["size"] * (1.1 + t * 2.2))
            node.show()

        if hand.pinching or hand.charge > 0.04 or self.cast_flash > 0.04:
            core_scale = 0.14 + 0.45 * hand.charge + 0.20 * self.cast_flash
            self.charge_core.setPos(0.0, -0.16, 0.0)
            self.charge_core.setScale(core_scale)
            self.charge_core.setColorScale(
                1.0, 0.80 + 0.18 * hand.charge, 0.52 + 0.42 * hand.charge,
                presence * min(1.0, 0.22 + hand.charge * 0.62
                               + self.cast_flash * 0.5))
            self.charge_core.show()
            phase = now * (2.0 + 4.0 * hand.charge) + self.seed_phase
            theta = np.linspace(0.0, math.tau * 1.25, RIBBON_SAMPLES) + phase
            radius = 0.22 + 0.25 * hand.charge
            orbit = origin[None, :] + np.stack(
                (np.cos(theta) * radius, np.sin(theta) * radius * 0.72),
                axis=1)
            charge_palette = (
                (0.82, 0.16, 0.06, 0.84),
                (1.0, 0.55, 0.12, 0.58),
                (1.0, 0.89, 0.56, 0.92),
            )
            self.charge_orbit.update(
                orbit, origin, now, 0.8, 0.8 + hand.charge * 0.6,
                charge_palette,
                alpha_scale=presence * (0.45 + 0.55 * hand.charge))
        else:
            self.charge_core.hide()
            self.charge_orbit.path.hide()
