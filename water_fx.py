"""Water bending upgrade: ElementWorld subclass. Other elements are unchanged."""

import math

import numpy as np

from elements import DynamicMesh, ElementWorld, _texture, ribbon_geometry

HALF_W, HALF_H = 8.0, 4.5          # visible area (16:9, WORLD_HEIGHT = 9)
DROPS = 28
CORNERS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)


def stretch_matrix(vel):
    """Lengthen along the motion and thin across it, like a drop of liquid."""
    speed = np.linalg.norm(vel)
    if speed < 0.3:
        return np.eye(3)
    d = vel / speed
    s = min(speed * 0.045, 0.45)
    along = np.outer(d, d)
    return along * (1 + s) + (np.eye(3) - along) / math.sqrt(1 + s)


def draw_sprites(mesh, sprites):
    """Draw [(position, radius, rgba), ...] for this frame only."""
    if not sprites:
        mesh.draw(np.zeros((0, 9)), np.zeros((0, 3), int))
        return
    pos, size, color = (np.array(v, float)
                        for v in zip(*[sp[:3] for sp in sprites]))
    shape = np.array([sp[3] if len(sp) > 3 else np.eye(3) for sp in sprites])
    verts = np.zeros((len(sprites), 4, 9))
    verts[:, :, 0:3] = pos[:, None, :]
    quad = np.insert(CORNERS, 1, 0, axis=1)[None] * size[:, None, None]
    verts[:, :, 0:3] += quad @ shape
    verts[:, :, 3:7] = color[:, None, :]
    verts[:, :, 7:9] = (CORNERS + 1) / 2
    base = np.arange(len(sprites))[:, None, None] * 4
    indices = base + np.array([(0, 1, 2), (0, 2, 3)])
    mesh.draw(verts.reshape(-1, 9), indices.reshape(-1, 3))


class WaterWorld(ElementWorld):
    def __init__(self, parent):
        super().__init__(parent)
        y, x = np.mgrid[-1:1:128j, -1:1:128j]
        r = np.hypot(x, y)
        shell = (0.15 + 0.85 * r ** 5) * np.clip((1 - r) * 16, 0, 1)
        soft = np.clip(1 - r, 0, 1) ** 1.6
        self.shell = DynamicMesh(parent, _texture("shell", shell), sort=15)
        self.beads = DynamicMesh(
            parent, _texture("bead", np.clip((1 - r) * 4, 0, 1)), sort=32)
        self.shine = DynamicMesh(
            parent, _texture("shine", soft), additive=True, sort=41)
        self.rings = DynamicMesh(
            parent, self.ribbons.path.getTexture(), sort=22)
        self.splashes = []                     # [position, age, power]
        self._frame = ([], [], [])             # shell, beads, shine

    def _orb(self, c, radius, phase, vel):
        shell, beads, shine = self._frame
        pulse = 1 + 0.05 * math.sin(self.now * 9)
        m = stretch_matrix(vel)
        tail = -vel * 0.035                 # blobs that drag behind
        length = np.linalg.norm(tail)
        if length > 0.15:
            tail *= min(1.0, radius * 1.3 / length)
            for k, size in ((0.7, 0.6), (1.15, 0.38)):
                shell.append((c + tail * k, radius * size,
                              (0.1, 0.5, 0.95, 0.6), m))
        shell.append((c, radius * pulse, (0.05, 0.45, 0.95, 0.75), m))
        shell.append((c + (math.sin(phase) * radius * 0.12, 0, 0),
                      radius * 0.78, (0.25, 0.75, 1.0, 0.45), m))
        # white-blue core, then additive halo
        shine.append((c, radius * 0.95 * pulse, (0.15, 0.55, 1.0, 0.7)))
        beads.append((c, radius * 0.17 * pulse, (0.9, 0.98, 1.0, 0.95)))
        shine.append((c, radius * 0.45 * pulse, (0.8, 0.95, 1.0, 0.95)))
        shine.append((c + (-0.38 * radius, 0, 0.42 * radius), radius * 0.22,
                      (1.0, 1.0, 1.0, 0.8)))

    def _droplets(self, c, radius, phase, vel):
        i = np.arange(DROPS)
        a = i * 2.39996 + phase * (0.55 + (i % 5) * 0.13)
        tilt = i * 1.7
        r = radius * (1.2 + 0.28 * ((i * 7) % 11) / 10)
        offs = np.stack([np.cos(a), np.sin(a) * np.cos(tilt),
                         np.sin(a) * np.sin(tilt)], axis=1) * r[:, None]
        offs = offs @ stretch_matrix(vel)
        drag = vel * (0.012 + 0.012 * (i % 4))[:, None]   # uneven trailing
        for k, off in enumerate(offs):
            near = 0.5 - 0.5 * off[1] / r[k]       # camera looks along +Y
            self._frame[1].append((
                c + off - drag[k], 0.028 + 0.04 * near + 0.008 * (k % 3),
                (0.6 + 0.35 * near, 0.88, 1.0, 0.4 + 0.6 * near)))

    def _orbit_ribbons(self, c, radius, phase, vel, ribbons):
        m = stretch_matrix(vel)
        for k, (speed, tilt) in enumerate(((1.0, 0.35), (-1.3, 1.45),
                                           (0.75, -1.05))):
            theta = np.linspace(0, 4.3, 40) + phase * speed + k * 2.1
            yaw = self.now * (0.5 + 0.3 * k) * (-1) ** k
            x = np.cos(theta)
            y = np.sin(theta) * math.cos(tilt)
            z = np.sin(theta) * math.sin(tilt)
            # spin each orbit plane about the view axis
            x, z = (x * math.cos(yaw) - z * math.sin(yaw),
                    x * math.sin(yaw) + z * math.cos(yaw))
            wobble = 1 + 0.07 * np.sin(theta * 3 + self.now * 6 + k)
            ring = np.stack([x, y, z], axis=1) * (radius * 1.12 *
                                                  wobble)[:, None]
            pts = c + ring @ m
            near = np.clip(0.5 - 0.5 * y, 0, 1)[:, None]
            for width, rgb, alpha in ((0.17, (0.04, 0.36, 0.88), 0.8),
                                      (0.06, (0.75, 0.95, 1.0), 0.95)):
                color = np.zeros((len(pts), 4))
                color[:, :3] = rgb
                color[:, 3:] = alpha * (0.3 + 0.7 * near)
                ribbons.append(ribbon_geometry(
                    pts, width * (0.45 + 0.55 * radius), color))

    def _bend(self, b, dt, ribbons):
        if self.element != "water":
            super()._bend(b, dt, ribbons)
            return
        target = 0.55 + 0.75 * b.charge           # charging grows the sphere
        if self.now - getattr(b, "stamp", -1.0) > 0.1:    # new or re-entered
            b.soft, b.vel, b.radius = b.pos.copy(), np.zeros(3), target
        b.stamp = self.now

        # Damped spring: the water trails the palm, overshoots and settles.
        steps = max(1, math.ceil(dt / 0.01))
        for _ in range(steps):
            b.vel += ((b.pos - b.soft) * 220 - b.vel * 19) * (dt / steps)
            b.soft += b.vel * (dt / steps)
        b.radius += (target - b.radius) * (1 - math.exp(-12 * dt))

        b.angle += dt * (3.0 + 5.0 * b.charge
                         + min(np.linalg.norm(b.vel), 10) * 0.35)
        c, radius = b.soft, b.radius
        self._orb(c, radius, b.angle, b.vel)
        self._droplets(c, radius, b.angle, b.vel)
        self._orbit_ribbons(c, radius, b.angle, b.vel, ribbons)

        wake = b.trails[0]                        # follows a moving hand
        wake.append((c.copy(), self.now))
        while wake and self.now - wake[0][1] > 0.3:
            wake.pop(0)
        if len(wake) > 2 and np.linalg.norm(wake[-1][0] - wake[0][0]) > 0.5:
            self._water_ribbon([p for p, _ in wake], radius * 0.35, ribbons)

    def _launch(self, b, velocity):
        count = len(self.projectiles)
        super()._launch(b, velocity)
        if self.element == "water" and len(self.projectiles) > count:
            # start where the sphere is drawn, not at the raw palm
            self.projectiles[-1].pos = getattr(b, "soft", b.pos).copy()

    def _fly(self, p, dt, ribbons):
        super()._fly(p, dt, ribbons)
        if p.element != "water":
            return
        radius = 0.4 + 0.5 * p.power
        self._orb(p.pos, radius, p.age * 14, p.vel)
        self._droplets(p.pos, radius * 0.8, p.age * 14, p.vel)
        x, z = p.pos[0], p.pos[2]
        left = p.age > 0.1 and (abs(x) > HALF_W - 0.3 or abs(z) > HALF_H - 0.3)
        if left or p.age > 1.6:
            self._splash(p)
            p.age = 99.0                          # base update() removes it

    def _splash(self, p):
        pos = np.clip(p.pos, (-HALF_W + 0.4, -1, -HALF_H + 0.4),
                      (HALF_W - 0.4, 1, HALF_H - 0.4))
        self.splashes.append([pos, 0.0, p.power])
        for _ in range(int(80 + 80 * p.power)):
            a = np.random.uniform(0, math.tau)
            v = np.array((math.cos(a), 0, math.sin(a)))
            self.droplet(pos, v * np.random.uniform(3, 9) + (0, 0, 1.5), 2.0)

    def update(self, dt):
        self._frame = ([], [], [])
        super().update(dt)
        rings = []
        for s in list(self.splashes):
            pos, s[1], power = s[0], s[1] + dt, s[2]
            t = s[1] / 0.55
            if t >= 1:
                self.splashes.remove(s)
                continue
            a = np.linspace(0, math.tau, 48)
            circle = np.stack([np.cos(a), np.zeros(48), np.sin(a)], axis=1)
            for scale in (1.0, 0.6):
                rad = (0.3 + (2.0 + 1.5 * power) * math.sqrt(t)) * scale
                rings.append(ribbon_geometry(
                    pos + circle * rad, 0.2 * (1 - t) + 0.02,
                    (0.55, 0.85, 1.0, 1 - t)))
            self._frame[2].append((pos, 0.6 + 2.0 * t,
                                   (0.5, 0.85, 1.0, (1 - t) ** 2)))
        if rings:
            offsets = np.cumsum([0] + [len(v) for v, _ in rings[:-1]])
            self.rings.draw(
                np.concatenate([v for v, _ in rings]),
                np.concatenate([i + o for (_, i), o in zip(rings, offsets)]))
        else:
            self.rings.draw(np.zeros((0, 9)), np.zeros((0, 3), int))
        for mesh, sprites in zip((self.shell, self.beads, self.shine),
                                 self._frame):
            draw_sprites(mesh, sprites)