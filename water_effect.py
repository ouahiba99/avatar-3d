"""Water bending: spring-driven Catmull–Rom whip, orbital gather, and droplets."""

import math

import numpy as np

from element_particles import ElementParticleLayer
from effect_common import (
    RIBBON_SAMPLES,
    WATER_FLICK_SPEED,
    WATER_HISTORY_SECONDS,
    RibbonMesh,
    catmull_rom_path,
    make_sphere,
)


class WaterEffect:
    def __init__(self, parent, particles, hand_id):
        self.root = parent
        self.particles = particles
        self.ribbon = RibbonMesh(parent, f"water-ribbon-{hand_id}")
        self.launch_ribbon = RibbonMesh(
            parent, f"water-launch-{hand_id}", width=0.32)
        self.ripples = [
            RibbonMesh(parent, f"water-ripple-{hand_id}-{i}", width=0.11)
            for i in range(2)
        ]
        self.orb = make_sphere(
            parent, f"water-paired-orb-{hand_id}",
            (1.0, 1.0, 1.0, 1.0), 0.1, 10, 7)
        self.orb.setColorScale(0.08, 0.52, 0.58, 0.42)
        self.droplets = ElementParticleLayer(
            parent, f"water-droplets-{hand_id}", (0.48, 0.84, 1.0, 0.78),
            pool=24, birth_rate=0.065, lifetime=0.62, size=0.11,
            launch=(0.0, 0.0, 0.3), amplitude=0.9,
            amplitude_spread=0.55)
        self.bubbles = ElementParticleLayer(
            parent, f"water-bubbles-{hand_id}", (0.72, 0.98, 1.0, 0.48),
            pool=8, birth_rate=0.13, lifetime=1.2, size=0.055,
            launch=(0.0, 0.0, 0.18), amplitude=0.10,
            amplitude_spread=0.08)
        self.head = None
        self.head_velocity = np.zeros(2, dtype=np.float32)
        self.history = []
        self.launch = None
        self.drop_clock = 0.0
        self.drop_cursor = 0
        self.flick_armed = True
        self.orbit_phase = 0.0
        self.still_time = 0.0
        self.splash = None
        self.active = False
        self.tracking_present = True
        self.set_active(False)

    def set_active(self, active):
        self.active = active
        if active:
            self.head = None
            self.head_velocity.fill(0.0)
            self.history.clear()
            self.launch = None
            self.flick_armed = True
            self.still_time = 0.0
            self.drop_clock = 0.0
            self.splash = None
            for item in self.particles:
                item["drop_age"] = -1.0
            self.orb.hide()
        else:
            self.ribbon.path.hide()
            self.launch_ribbon.path.hide()
            self.orb.hide()
            self.head = None
            self.history.clear()
            self.launch = None
            self.splash = None
            for ripple in self.ripples:
                ripple.path.hide()
        self.droplets.set_active(active)
        self.bubbles.set_active(False)

    def set_tracking_present(self, present):
        self.tracking_present = present
        self.droplets.set_active(self.active and present)
        self.bubbles.set_active(
            self.active and present and self.still_time > 0.22)

    def set_quality(self, factor):
        self.droplets.set_quality(factor)
        self.bubbles.set_quality(factor)

    def destroy(self):
        self.droplets.destroy()
        self.bubbles.destroy()

    def update(self, now, dt, hand, pair_scale, pair_center, draw_pair_orb,
               presence=1.0):
        target = np.array((hand.x, hand.z), dtype=np.float32)
        if self.head is None:
            self.head = target.copy()
        steps = max(1, math.ceil(dt / 0.008))
        step = dt / steps
        for _ in range(steps):
            acceleration = ((target - self.head) * 92.0
                            - self.head_velocity * 15.0)
            self.head_velocity += acceleration * step
            self.head += self.head_velocity * step
        self.root.setPos(float(self.head[0]), 0, float(self.head[1]))
        self.droplets.set_position((0.0, 0.0))
        self.bubbles.set_position((0.0, 0.0))

        speed = math.hypot(hand.vx, hand.vz)
        self.droplets.set_velocity((hand.vx * 0.3, hand.vz * 0.3), 0.35)
        self.bubbles.set_active(
            self.active and self.tracking_present and self.still_time > 0.22)
        self.orbit_phase += dt * (2.0 + min(speed, 8.0) * 0.4)
        self.still_time = self.still_time + dt if speed < 0.65 else 0.0
        if speed < 2.0:
            self.flick_armed = True

        sample = np.array((hand.x, hand.z), dtype=np.float32)
        if (not self.history
                or now - self.history[-1][0] >= 0.025
                or np.linalg.norm(sample - self.history[-1][1]) > 0.035):
            self.history.append((now, sample))
        while self.history and now - self.history[0][0] > WATER_HISTORY_SECONDS:
            self.history.pop(0)
        if len(self.history) < 2:
            self.history.insert(0, (now - 0.025, target.copy()))

        history_points = np.array([point for _, point in self.history],
                                  dtype=np.float32)
        trail = catmull_rom_path(history_points)[::-1]
        trail[0] = self.head
        calm = min(1.0, max(0.0, (self.still_time - 0.08) / 0.42))
        pair_strength = min(1.0, max(0.0, (pair_scale - 1.0) / 0.65))
        orbit_mix = max(calm, pair_strength * 0.72)
        # Compress tightly on fist or pinch; never enlarge when closing the hand.
        if hand.fist:
            gesture_scale = 0.52
        elif hand.open_palm:
            gesture_scale = 1.18
        elif hand.pinching:
            gesture_scale = 0.88 - 0.30 * hand.charge
        else:
            gesture_scale = 0.96

        # Reference anchor placement:
        # - Two hands (Panel 1 Spiral Pull): centered cleanly between both palms.
        # - Calm open palm (Panel 3 Mist Lift): lift slightly above the cupped palm.
        # - Sweeping whip (Panel 4 Whip Splash): anchor forward along palm/fingertips.
        palm_dx = float(getattr(hand, "palm_dx", 0.0))
        palm_dz = float(getattr(hand, "palm_dz", 1.0))
        if pair_strength > 0.02 and pair_center is not None:
            center = np.asarray(pair_center, dtype=np.float32)
        elif calm > 0.35 and hand.open_palm:
            center = self.head + np.array((palm_dx * 0.12, 0.42 + 0.25 * calm), dtype=np.float32)
        else:
            center = self.head + np.array((palm_dx * 0.18, palm_dz * 0.18), dtype=np.float32)

        u = np.linspace(0.0, 1.0, RIBBON_SAMPLES)
        theta = (self.orbit_phase + getattr(hand, "rotation", 0.0) * 0.35
                 - u * math.tau * 1.45)
        orbit_radius = (0.08 + 0.88 * u) * pair_scale * gesture_scale
        orbit = center[None, :] + np.stack(
            (np.cos(theta) * orbit_radius,
             np.sin(theta) * orbit_radius * 0.72), axis=1)
        if pair_strength > 0:
            blend = np.clip((u - 0.08) / 0.60, 0.0, 1.0) * orbit_mix
            blend[:5] *= pair_strength * 0.28
        else:
            blend = np.full_like(u, orbit_mix)
        path = trail * (1.0 - blend[:, None]) + orbit * blend[:, None]
        show_orb = (pair_strength > 0.02
                    or (hand.pinching and hand.charge > 0.08))
        if show_orb and draw_pair_orb:
            orb_center = center if pair_strength > 0.02 else self.head + np.array((palm_dx * 0.15, palm_dz * 0.15), dtype=np.float32)
            self.orb.setPos(float(orb_center[0] - self.head[0]), -0.12,
                            float(orb_center[1] - self.head[1]))
            charge_alpha = 0.28 + 0.30 * hand.charge
            self.orb.setColorScale(0.08, 0.52, 0.58,
                                   charge_alpha * presence)
            # Keep pinched water orb compact (never balloons on fist).
            orb_scale = (0.16 + 0.32 * pair_strength
                         + 0.14 * hand.charge) * (0.68 if hand.fist else 1.0)
            self.orb.setScale(orb_scale * min(pair_scale, 1.35))
            self.orb.show()
        else:
            self.orb.hide()

        should_cast = (hand.cast_event or speed >= WATER_FLICK_SPEED)
        if (hand.tracked and should_cast and self.flick_armed):
            direction = np.array((hand.vx, hand.vz), dtype=np.float32)
            if hand.cast_event and speed < 0.8:
                direction = np.array((hand.cast_dx, hand.cast_dz),
                                     dtype=np.float32)
            direction /= max(float(np.linalg.norm(direction)), 1e-5)
            launch_speed = min(14.0, max(
                7.0, speed * 0.82 + hand.cast_strength * 3.0))
            self.launch = {
                "pos": self.head.copy(),
                "vel": direction * launch_speed,
                "age": 0.0,
                "trail": [self.head.copy()],
            }
            self.flick_armed = False

        acceleration = math.hypot(getattr(hand, "ax", 0.0),
                                  getattr(hand, "az", 0.0))
        energy = min(1.0, 0.28 + speed * 0.10 + calm * 0.2
                     + min(acceleration / 180.0, 0.22) + hand.charge * 0.25)
        water_palette = (
            (0.024, 0.231, 0.349, 0.88),
            (0.031, 0.494, 0.545, 0.64),
            (0.85, 0.98, 1.0, 0.96),
        )
        self.ribbon.update(path, self.head, now, energy, pair_scale,
                           water_palette, alpha_scale=presence)
        if self.launch is not None:
            self.launch["age"] += dt
            self.launch["vel"] *= math.exp(-0.45 * dt)
            self.launch["vel"][1] -= 1.15 * dt
            self.launch["pos"] += self.launch["vel"] * dt
            self.launch["trail"].append(self.launch["pos"].copy())
            self.launch["trail"] = self.launch["trail"][-RIBBON_SAMPLES:]
            launch_path = catmull_rom_path(self.launch["trail"])[::-1]
            if self.launch["age"] < 1.15:
                self.launch_ribbon.update(
                    launch_path, self.head, now,
                    max(0.0, 1.0 - self.launch["age"] / 1.15), pair_scale,
                    water_palette, alpha_scale=presence)
            else:
                self.launch_ribbon.path.hide()
                self.splash = {"pos": self.launch["pos"].copy(), "age": 0.0}
                self.launch = None
        else:
            self.launch_ribbon.path.hide()

        if self.splash is not None:
            self.splash["age"] += dt
            t = min(self.splash["age"] / 0.82, 1.0)
            if t >= 1.0:
                self.splash = None
                for ripple in self.ripples:
                    ripple.path.hide()
            else:
                theta = np.linspace(0.0, math.tau, RIBBON_SAMPLES)
                circle = np.stack((np.cos(theta), np.sin(theta)), axis=1)
                for i, ripple in enumerate(self.ripples):
                    radius = (0.16 + 1.25 * t) * (1.0 + 0.32 * i)
                    ring_points = self.splash["pos"][None, :] + circle * radius
                    ripple_palette = (
                        (0.06, 0.50, 0.57, 0.58),
                        (0.19, 0.78, 0.76, 0.30),
                        (0.85, 0.98, 1.0, 0.74),
                    )
                    ripple.update(ring_points, self.head, now, 0.5,
                                  0.78 - 0.25 * t, ripple_palette,
                                  alpha_scale=(1.0 - t) * presence)
        else:
            for ripple in self.ripples:
                ripple.path.hide()

        if getattr(hand, "tracked", True):
            self.drop_clock += dt
        else:
            self.drop_clock = 0.0
        while (getattr(hand, "tracked", True) and speed > 2.5
               and self.drop_clock >= 0.085):
            self.drop_clock -= 0.085
            item = self.particles[self.drop_cursor]
            self.drop_cursor = (self.drop_cursor + 1) % 28
            index = min(len(path) - 1,
                        int((self.drop_cursor + 1) / 29 * (len(path) - 1)))
            item["drop_pos"] = path[index].copy()
            direction = np.array((hand.vx, hand.vz), dtype=np.float32)
            direction /= max(float(np.linalg.norm(direction)), 1e-5)
            sign = -1.0 if math.sin(item["phase"] * 13.0) < 0 else 1.0
            normal = np.array((-direction[1], direction[0]), dtype=np.float32)
            item["drop_vel"] = (direction * 0.22
                                 + normal * sign * (0.9 + 0.5 * abs(
                                     math.cos(item["phase"]))))
            item["drop_age"] = 0.0

        for i, item in enumerate(self.particles):
            node = item["node"]
            if i >= 28:
                node.hide()
                continue
            node.show()
            node.setColorScale(0.08, 0.54 + (i % 4) * 0.08,
                               0.58 + (i % 2) * 0.15, 0.82 * presence)
            if item["drop_age"] >= 0.0:
                item["drop_age"] += dt
                item["drop_vel"][1] -= 3.6 * dt
                item["drop_pos"] += item["drop_vel"] * dt
                if item["drop_age"] < 0.42:
                    point = item["drop_pos"] - self.head
                    node.setPos(float(point[0]), -0.035, float(point[1]))
                    node.setScale(item["size"]
                                  * (1.0 - item["drop_age"] * 0.8))
                    continue
                item["drop_age"] = -1.0
            index = min(len(path) - 1, int((i + 1) / 29 * (len(path) - 1)))
            point = path[index] - self.head
            wobble = math.sin(now * (3.2 + i % 4) + item["phase"])
            node.setPos(float(point[0] + wobble * 0.035),
                        -0.025 * (i % 2),
                        float(point[1] + math.cos(item["phase"] + now) * 0.035))
            node.setScale(item["size"] * (0.65 + 0.45 * energy))
