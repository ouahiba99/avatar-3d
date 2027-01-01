"""3D elemental effects for avatar_3d.py. Everything is generated in code."""

import math
import random

import numpy as np
from panda3d.core import (
    ColorBlendAttrib, Geom, GeomNode, GeomTriangles, GeomVertexArrayFormat,
    GeomVertexData, GeomVertexFormat, GeomVertexWriter, InternalName,
    OmniBoundingVolume, Texture, TransparencyAttrib, Vec3,
)


# ---------------------------------------------------------------- textures
def _texture(name, alpha):
    """White RGBA texture whose transparency comes from `alpha` (0..1)."""
    h, w = alpha.shape
    pixels = np.full((h, w, 4), 255, np.uint8)
    pixels[..., 3] = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    tex = Texture(name)
    tex.setup2dTexture(w, h, Texture.T_unsigned_byte, Texture.F_rgba)
    tex.setRamImage(pixels.tobytes())
    tex.setWrapU(Texture.WM_clamp)
    tex.setWrapV(Texture.WM_clamp)
    return tex


def make_textures():
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    r = np.hypot(x, y)
    return {
        "soft": _texture("soft", np.clip(1 - r, 0, 1) ** 1.6),
        "drop": _texture("drop", np.clip((1 - r) * 4, 0, 1)),
        "leaf": _texture("leaf", np.clip((1 - np.hypot(x, y * 2.3)) * 5, 0, 1)),
        # Soft edges across a ribbon (V direction).
        "ribbon": _texture("ribbon", np.clip(1 - np.abs(y), 0, 1) ** 0.6),
    }


# ---------------------------------------------------------- dynamic meshes
def _vertex_format():
    array = GeomVertexArrayFormat()
    array.addColumn(InternalName.getVertex(), 3, Geom.NT_float32, Geom.C_point)
    array.addColumn(InternalName.getColor(), 4, Geom.NT_float32, Geom.C_color)
    array.addColumn(InternalName.getTexcoord(), 2, Geom.NT_float32,
                    Geom.C_texcoord)
    return GeomVertexFormat.registerFormat(GeomVertexFormat(array))


class DynamicMesh:
    """A textured triangle mesh that is rebuilt every frame."""

    def __init__(self, parent, texture, additive=False, sort=0):
        self.format = _vertex_format()
        self.node = GeomNode("dynamic")
        self.node.setBounds(OmniBoundingVolume())
        self.node.setFinal(True)
        self.path = parent.attachNewNode(self.node)
        self.path.setTexture(texture)
        self.path.setLightOff(1)
        self.path.setTwoSided(True)
        self.path.setDepthWrite(False)
        self.path.setBin("fixed", sort)
        if additive:
            self.path.setAttrib(ColorBlendAttrib.make(
                ColorBlendAttrib.MAdd,
                ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
        else:
            self.path.setTransparency(TransparencyAttrib.MAlpha)

    def draw(self, vertices, indices):
        """vertices: (N, 9) float array. indices: (M, 3) int array."""
        self.node.removeAllGeoms()
        if not len(indices):
            return
        data = GeomVertexData("d", self.format, Geom.UHStream)
        data.uncleanSetNumRows(len(vertices))
        memoryview(data.modifyArray(0)).cast("B")[:] = (
            np.ascontiguousarray(vertices, np.float32).tobytes())
        tris = GeomTriangles(Geom.UHStream)
        tris.setIndexType(Geom.NT_uint32)
        handle = tris.modifyVertices()
        handle.uncleanSetNumRows(indices.size)
        memoryview(handle).cast("B")[:] = (
            np.ascontiguousarray(indices, np.uint32).tobytes())
        geom = Geom(data)
        geom.addPrimitive(tris)
        self.node.addGeom(geom)


class Particles:
    """A pool of camera-facing sprites simulated with numpy."""

    CAPACITY = 2500

    def __init__(self, parent, texture, additive=False, sort=0):
        self.mesh = DynamicMesh(parent, texture, additive, sort)
        n = self.CAPACITY
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self.age = np.ones(n)
        self.life = np.zeros(n)
        self.size = np.zeros((n, 2))          # start, end
        self.color = np.zeros((n, 2, 4))      # start, end
        self.angle = np.zeros(n)
        self.spin = np.zeros(n)
        self.gravity = np.zeros(n)
        self.next = 0

    def emit(self, pos, vel, life, size, color, gravity=0.0, spin=0.0):
        i = self.next
        self.next = (i + 1) % self.CAPACITY
        self.pos[i], self.vel[i] = pos, vel
        self.age[i], self.life[i] = 0.0, life
        self.size[i], self.color[i] = size, color
        self.angle[i] = random.uniform(0, math.tau)
        self.spin[i] = spin
        self.gravity[i] = gravity

    def update(self, dt):
        self.age += dt
        self.vel[:, 2] += self.gravity * dt
        self.vel *= math.exp(-1.2 * dt)       # air drag
        self.pos += self.vel * dt
        self.angle += self.spin * dt

        live = np.nonzero(self.age < self.life)[0]
        n = len(live)
        if not n:
            self.mesh.draw(np.zeros((0, 9)), np.zeros((0, 3)))
            return
        t = (self.age[live] / self.life[live])[:, None]
        size = self.size[live, 0:1] * (1 - t) + self.size[live, 1:2] * t
        color = self.color[live, 0] * (1 - t) + self.color[live, 1] * t

        c, s = np.cos(self.angle[live]), np.sin(self.angle[live])
        corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
        verts = np.zeros((n, 4, 9))
        for k, (cx, cz) in enumerate(corners):
            verts[:, k, 0] = self.pos[live, 0] + (cx * c - cz * s) * size[:, 0]
            verts[:, k, 1] = self.pos[live, 1]
            verts[:, k, 2] = self.pos[live, 2] + (cx * s + cz * c) * size[:, 0]
            verts[:, k, 7:9] = ((cx + 1) / 2, (cz + 1) / 2)
        verts[:, :, 3:7] = color[:, None, :]
        base = np.arange(n)[:, None, None] * 4
        indices = base + np.array([(0, 1, 2), (0, 2, 3)])
        self.mesh.draw(verts.reshape(-1, 9), indices.reshape(-1, 3))


def ribbon_geometry(points, width, color):
    """Tapered strip through `points` (oldest first)."""
    n = len(points)
    p = np.asarray(points)
    tangent = np.gradient(p, axis=0)
    normal = np.stack([-tangent[:, 2], np.zeros(n), tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)

    u = np.linspace(0, 1, n)                       # 0 = tail, 1 = head
    half = width * np.sin(np.pi * (0.04 + 0.9 * u)) ** 0.8
    half *= 1 + 0.18 * np.sin(u * 23)              # uneven, liquid edge
    verts = np.zeros((n, 2, 9))
    for side, sign in enumerate((-1, 1)):
        verts[:, side, 0:3] = p + normal * (half * sign)[:, None]
        verts[:, side, 3:7] = color
        verts[:, side, 6] *= np.clip(u * 2.2, 0, 1)
        verts[:, side, 7] = u
        verts[:, side, 8] = side
    a = np.arange(n - 1) * 2
    indices = np.concatenate([
        np.stack([a, a + 1, a + 2], axis=1),
        np.stack([a + 2, a + 1, a + 3], axis=1)])
    return verts.reshape(-1, 9), indices


# ------------------------------------------------------------------- rocks
def make_boulder(parent, radius, rng):
    """Jagged, flat-shaded 3D rock made from a distorted icosahedron."""
    g = (1 + 5 ** 0.5) / 2
    base = [Vec3(*v) for v in (
        (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
        (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1),
        (-g, 0, 1))]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for v in base:
        v.normalize()

    cache = {}

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = base[a] + base[b]
            m.normalize()
            base.append(m)
            cache[key] = len(base) - 1
        return cache[key]

    fine = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        fine += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]

    stretch = Vec3(rng.uniform(0.8, 1.25), rng.uniform(0.8, 1.1),
                   rng.uniform(0.7, 1.15))
    points = []
    for v in base:
        k = radius * rng.uniform(0.7, 1.25)
        points.append(Vec3(v.x * stretch.x, v.y * stretch.y,
                           v.z * stretch.z) * k)

    data = GeomVertexData("rock", GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vertex = GeomVertexWriter(data, "vertex")
    normal = GeomVertexWriter(data, "normal")
    color = GeomVertexWriter(data, "color")
    tris = GeomTriangles(Geom.UHStatic)
    for i, (a, b, c) in enumerate(fine):
        n = (points[b] - points[a]).cross(points[c] - points[a])
        n.normalize()
        shade = rng.uniform(0.8, 1.15)
        for p in (points[a], points[b], points[c]):
            vertex.addData3(p)
            normal.addData3(n)
            color.addData4(0.47 * shade, 0.38 * shade, 0.27 * shade, 1)
        tris.addVertices(i * 3, i * 3 + 1, i * 3 + 2)
    geom = Geom(data)
    geom.addPrimitive(tris)
    node = GeomNode("rock")
    node.addGeom(geom)
    return parent.attachNewNode(node)


class Rock:
    def __init__(self, parent, start, size):
        self.node = make_boulder(parent, size, random.Random())
        self.size = size
        self.pos = np.array(start, float)
        self.vel = np.zeros(3)
        self.spin = np.random.uniform(-90, 90, 3)
        self.hpr = np.random.uniform(0, 360, 3)

    def follow(self, target, dt):
        """Damped spring: rocks feel heavy and lag behind the hand."""
        self.vel += ((target - self.pos) * 28 - self.vel * 8) * dt
        self.move(dt)

    def move(self, dt):
        self.pos += self.vel * dt
        self.hpr += self.spin * dt
        self.node.setPos(*self.pos)
        self.node.setHpr(*self.hpr)


# -------------------------------------------------------------- the world
FLAME = [(1.0, 0.85, 0.35, 0.9), (0.9, 0.12, 0.0, 0.0)]


class Bender:
    """One hand's element: the stream that swirls around it."""

    def __init__(self):
        self.pos = None
        self.last_pos = None
        self.angle = random.uniform(0, math.tau)
        self.trails = [[], [], []]     # (position, time) per strand
        self.rocks = []
        self.charge = 0.0
        self.fist = False
        self.seen = 0.0


class Projectile:
    def __init__(self, element, pos, vel, power):
        self.element = element
        self.pos = pos.copy()
        self.vel = vel.copy()
        self.power = power
        self.age = 0.0
        self.trail = []


class ElementWorld:
    def __init__(self, parent):
        self.parent = parent
        tex = make_textures()
        self.body = Particles(parent, tex["soft"], sort=10)
        self.ribbons = DynamicMesh(parent, tex["ribbon"], sort=20)
        self.drops = Particles(parent, tex["drop"], sort=30)
        self.leaves = Particles(parent, tex["leaf"], sort=31)
        self.glow = Particles(parent, tex["soft"], additive=True, sort=40)
        self.benders = {}
        self.projectiles = []
        self.thrown = []               # loose rocks
        self.element = "air"
        self.now = 0.0

    def set_element(self, element):
        if element == self.element:
            return
        self.element = element
        for bender in self.benders.values():
            self._drop(bender)
            bender.charge = 0.0

    def _drop(self, bender):
        for rock in bender.rocks:
            self.thrown.append(rock)
        bender.rocks = []
        bender.trails = [[], [], []]

    # ---- particle recipes -------------------------------------------------
    def flame(self, pos, spread, scale, vel=(0, 0, 0)):
        jitter = np.random.normal(0, spread, 3) * (1, 0.4, 1)
        v = np.array(vel) + np.random.normal(0, 0.25, 3) + (0, 0, 0.4)
        life = random.uniform(0.5, 0.95)
        self.body.emit(pos + jitter, v, life, (0.34 * scale, 0.08),
                       [(1.0, 0.45, 0.02, 0.85), (0.6, 0.04, 0.0, 0.0)],
                       gravity=2.0)
        self.glow.emit(pos + jitter * 0.5, v, life * 0.7,
                       (0.23 * scale, 0.03), FLAME, gravity=2.0)
        if random.random() < 0.06:     # spark
            self.glow.emit(pos, v + np.random.normal(0, 1.8, 3), 0.8,
                           (0.05, 0.01), FLAME, gravity=-1.0)

    def droplet(self, pos, vel, scale=1.0):
        self.drops.emit(
            pos + np.random.normal(0, 0.12, 3),
            vel + np.random.normal(0, 0.9, 3),
            random.uniform(0.4, 0.9),
            (random.uniform(0.025, 0.075) * scale, 0.01),
            [(0.75, 0.93, 1.0, 0.95), (0.15, 0.55, 1.0, 0.0)], gravity=-6.0)

    def leaf(self, pos, vel):
        r, g = random.choice([(0.85, 0.45), (0.7, 0.62), (0.45, 0.6)])
        self.leaves.emit(
            pos + np.random.normal(0, 0.25, 3), vel, 1.0, (0.11, 0.08),
            [(r, g, 0.12, 1.0), (r, g, 0.12, 0.0)],
            gravity=-0.6, spin=random.uniform(-9, 9))

    def dust(self, pos, scale=1.0):
        self.body.emit(
            pos + np.random.normal(0, 0.25, 3), np.random.normal(0, 0.5, 3),
            random.uniform(0.5, 1.0), (0.10 * scale, 0.32 * scale),
            [(0.55, 0.45, 0.32, 0.45), (0.55, 0.45, 0.32, 0.0)])

    # ---- input -------------------------------------------------------------
    def hand(self, hand_id, x, z, vx, vz, fist, dt):
        b = self.benders.setdefault(hand_id, Bender())
        b.pos = np.array((x, 0.0, z))
        if b.last_pos is None:
            b.last_pos = b.pos.copy()
        b.seen = self.now

        if fist:
            b.charge = min(1.0, b.charge + dt / 1.2)
        elif b.fist and b.charge > 0.15:
            self._launch(b, np.array((vx, 0.0, vz)))
            b.charge = 0.0
        else:
            b.charge = 0.0
        b.fist = fist

    def _launch(self, b, velocity):
        speed = np.linalg.norm(velocity)
        direction = velocity / speed if speed > 2.0 else np.array((0, 0, 1.0))
        vel = direction * (7.0 + 7.0 * b.charge)
        if self.element == "earth":
            for rock in b.rocks:
                rock.vel = vel + np.random.normal(0, 1.0, 3) * (1, 0.3, 1)
                self.thrown.append(rock)
                for _ in range(6):
                    self.dust(rock.pos)
            b.rocks = []
        else:
            self.projectiles.append(
                Projectile(self.element, b.pos, vel, b.charge))
            b.trails = [[], [], []]

    # ---- simulation --------------------------------------------------------
    def update(self, dt):
        self.now += dt
        ribbons = []

        for hand_id, b in list(self.benders.items()):
            if self.now - b.seen > 0.3:          # hand left the picture
                self._drop(b)
                del self.benders[hand_id]
                continue
            self._bend(b, dt, ribbons)
            b.last_pos = b.pos.copy()

        hands = [b for b in self.benders.values()]
        if len(hands) == 2 and self.element in ("water", "air"):
            self._bridge(hands[0].pos, hands[1].pos, ribbons)

        for p in list(self.projectiles):
            self._fly(p, dt, ribbons)
            if p.age > 1.6:
                self.projectiles.remove(p)

        for rock in list(self.thrown):
            rock.vel[2] -= 12.0 * dt
            rock.move(dt)
            if rock.pos[2] < -6.0 or abs(rock.pos[0]) > 11.0:
                rock.node.removeNode()
                self.thrown.remove(rock)

        if ribbons:
            offset, verts, indices = 0, [], []
            for v, i in ribbons:
                verts.append(v)
                indices.append(i + offset)
                offset += len(v)
            self.ribbons.draw(np.concatenate(verts), np.concatenate(indices))
        else:
            self.ribbons.draw(np.zeros((0, 9)), np.zeros((0, 3), int))

        for system in (self.body, self.drops, self.leaves, self.glow):
            system.update(dt)

    def _bend(self, b, dt, ribbons):
        element = self.element
        if element == "earth":
            self._bend_earth(b, dt)
            return

        speed = 4.5 + 5.0 * b.charge
        radius = 1.25 * (1.0 - 0.6 * b.charge)   # a fist pulls it inward
        steps = 8 if element == "fire" else 4
        for step in range(1, steps + 1):
            t = self.now - dt + dt * step / steps
            centre = b.last_pos + (b.pos - b.last_pos) * step / steps
            b.angle += speed * dt / steps
            for k, trail in enumerate(b.trails):
                a = b.angle + k * math.tau / 3
                tilt = 0.45 + 0.25 * k
                r = radius * (1 + 0.15 * math.sin(t * 2.3 + k * 2))
                if element == "water":          # one long stream
                    a, tilt = b.angle, 0.55
                elif element == "air":
                    r *= 0.65 + 0.3 * k
                elif element == "fire":         # wide, upright ring
                    a, tilt, r = b.angle * 1.35, 1.0, radius * 1.15
                offset = np.array((
                    math.cos(a) * r,
                    math.sin(a) * r * 0.6,
                    math.sin(a) * r * tilt + math.cos(a * 0.5) * 0.25))
                trail.append((centre + offset, t))

        keep = {"water": 1.15, "air": 0.65, "fire": 0.0}[element]
        for k, trail in enumerate(b.trails):
            if element == "fire":
                if k == 0:                      # one burning arc
                    for pos, _ in trail:
                        self.flame(pos, 0.07, 1.0 + b.charge)
                trail.clear()
                continue
            while trail and self.now - trail[0][1] > keep:
                trail.pop(0)
            if len(trail) < 3 or (element == "water" and k):
                continue
            points = [p for p, _ in trail]
            if element == "water":
                self._water_ribbon(points, 0.30 + 0.15 * b.charge, ribbons)
                for _ in range(2):
                    self.droplet(points[random.randrange(len(points))],
                                 np.zeros(3))
            else:
                ribbons.append(ribbon_geometry(
                    points, 0.09, (0.92, 0.98, 1.0, 0.65)))
                if random.random() < 0.12:
                    self.leaf(points[-1], (points[-1] - points[-3]) * 7)

        if b.charge > 0:                        # glowing core while charging
            core = {"fire": (1.0, 0.5, 0.05), "water": (0.2, 0.65, 1.0),
                    "air": (0.8, 0.95, 1.0)}[element]
            size = 0.2 + 0.6 * b.charge
            self.glow.emit(b.pos, (0, 0, 0), 0.12, (size, size * 0.6),
                           [(*core, 0.55), (*core, 0.0)])

    def _bend_earth(self, b, dt):
        if len(b.rocks) < 5 and random.random() < dt * 6:
            start = (b.pos[0] + random.uniform(-2, 2), 0.0, -5.2)
            b.rocks.append(Rock(self.parent, start,
                                random.uniform(0.22, 0.45)))
            for _ in range(8):
                self.dust(np.array((start[0], 0.0, -4.3)), 1.8)

        b.angle += dt * (0.9 + 3.0 * b.charge)
        radius = 1.5 * (1.0 - 0.55 * b.charge)
        for i, rock in enumerate(b.rocks):
            a = b.angle + i * math.tau / 5
            target = b.pos + (math.cos(a) * radius, math.sin(a) * 0.9,
                              math.sin(a) * radius * 0.55)
            rock.follow(target, dt)
            if random.random() < dt * 8:
                self.dust(rock.pos, 0.6)

    def _water_ribbon(self, points, width, ribbons):
        p = np.asarray(points)
        ribbons.append(ribbon_geometry(p, width, (0.03, 0.32, 0.80, 0.72)))
        ribbons.append(ribbon_geometry(
            p + (0, -0.02, 0.03), width * 0.6, (0.22, 0.70, 1.0, 0.72)))
        ribbons.append(ribbon_geometry(
            p + (0, -0.04, width * 0.42), width * 0.14,
            (0.92, 0.99, 1.0, 0.95)))

    def _bridge(self, a, b, ribbons):
        """A flowing stream from one hand to the other."""
        u = np.linspace(0, 1, 40)[:, None]
        points = a * (1 - u) + b * u
        wave = np.sin(u[:, 0] * 9 - self.now * 7) * np.sin(u[:, 0] * np.pi)
        points[:, 2] += wave * 0.35 + np.sin(u[:, 0] * np.pi) * 0.5
        if self.element == "water":
            self._water_ribbon(points, 0.18, ribbons)
        else:
            ribbons.append(ribbon_geometry(
                points, 0.14, (0.9, 0.98, 1.0, 0.55)))

    def _fly(self, p, dt, ribbons):
        steps = 4
        for _ in range(steps):
            h = dt / steps
            p.age += h
            if p.element == "water":
                p.vel[2] -= 4.0 * h
            p.pos += p.vel * h
            p.trail.append(p.pos.copy())
            if p.element == "fire":
                for _ in range(2):
                    self.flame(p.pos, 0.12, 1.2 + p.power, p.vel * 0.12)
        del p.trail[:-36]

        if p.element == "water":
            self._water_ribbon(p.trail, 0.25 + 0.3 * p.power, ribbons)
            for _ in range(3):
                self.droplet(p.pos, p.vel * 0.3, 1.3)
        elif p.element == "air":
            trail = np.asarray(p.trail)
            side = np.array((-p.vel[2], 0.0, p.vel[0]))
            side /= np.linalg.norm(side)
            phase = np.linspace(0, 14, len(trail)) - p.age * 20
            for k in range(3):
                swirl = np.sin(phase + k * math.tau / 3) * (0.4 + p.power * 0.5)
                ribbons.append(ribbon_geometry(
                    trail + side * swirl[:, None], 0.11,
                    (0.93, 0.98, 1.0, 0.7)))
            if random.random() < 0.6:
                self.leaf(p.pos, p.vel * 0.3)