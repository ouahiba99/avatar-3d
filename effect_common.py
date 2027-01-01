"""Shared procedural geometry, filtering, and ribbon rendering for the elements."""

import math

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    InternalName,
    OmniBoundingVolume,
    Shader,
    TransparencyAttrib,
    Vec3,
)

WATER_FLICK_SPEED = 6.5
WATER_HISTORY_SECONDS = 0.62
RIBBON_SAMPLES = 48
MAX_EFFECT_SPEED = 20.0


class OneEuroFilter:
    """Low-latency adaptive filter for a single normalized coordinate."""

    def __init__(self, min_cutoff=1.2, beta=0.035, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.value = None
        self.derivative = 0.0
        self.timestamp = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def update(self, value, timestamp):
        if self.value is None:
            self.value = value
            self.timestamp = timestamp
            return value
        dt = max(timestamp - self.timestamp, 1e-4)
        raw_derivative = (value - self.value) / dt
        alpha_d = self._alpha(self.derivative_cutoff, dt)
        self.derivative += alpha_d * (raw_derivative - self.derivative)
        cutoff = self.min_cutoff + self.beta * abs(self.derivative)
        alpha = self._alpha(cutoff, dt)
        self.value += alpha * (value - self.value)
        self.timestamp = timestamp
        return self.value


def catmull_rom_path(points, samples=RIBBON_SAMPLES):
    """Resample a short 2D trail with a Catmull–Rom spline."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return np.repeat(points[:1], samples, axis=0)
    padded = np.vstack((points[0], points, points[-1]))
    segments = len(points) - 1
    result = np.empty((samples, 2), dtype=np.float32)
    for i, t in enumerate(np.linspace(0.0, segments, samples)):
        segment = min(int(t), segments - 1)
        u = t - segment
        p0, p1, p2, p3 = padded[segment:segment + 4]
        result[i] = 0.5 * (
            2 * p1 + (-p0 + p2) * u
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
            + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u
        )
    return result


WATER_VERTEX_SHADER = """
#version 120
uniform mat4 p3d_ModelViewProjectionMatrix;
attribute vec4 p3d_Vertex;
attribute vec4 p3d_Color;
attribute vec2 p3d_MultiTexCoord0;
varying vec4 waterColor;
varying vec2 waterUv;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    waterColor = p3d_Color;
    waterUv = p3d_MultiTexCoord0;
}
"""

WATER_FRAGMENT_SHADER = """
#version 120
uniform float time;
uniform float effectStyle;
varying vec4 waterColor;
varying vec2 waterUv;
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
float waterNoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
               mix(hash21(i + vec2(0.0, 1.0)),
                   hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}
void main() {
    vec2 flowUv = vec2(waterUv.x * 22.0 - time * 1.25,
                       waterUv.y * 2.5 + sin(waterUv.x * 4.0 - time) * 0.3);
    float noise = waterNoise2(flowUv) * 0.22
                + waterNoise2(flowUv * 2.1) * 0.10;
    vec3 color = waterColor.rgb;
    float alpha = waterColor.a;
    if (effectStyle < 0.5) {
        float caustic = 0.82 + 0.18 * sin(waterUv.x * 77.0 - time * 5.0
                                        + sin(waterUv.y * 9.0 + time) * 2.0);
        color *= (0.82 + noise) * caustic;
        alpha *= 0.82 + noise;
    } else if (effectStyle < 1.5) {
        float stream = 0.94 + 0.06 * sin(waterUv.x * 13.0 - time * 2.5
                                        + waterUv.y * 5.0);
        color *= stream;
        alpha *= 0.90 + 0.10 * stream;
    } else {
        float turbulence = waterNoise2(flowUv * 1.7 + vec2(0.0, -time * 2.0));
        float heat = clamp(0.25 + turbulence * 0.55
                           + 0.20 * sin(waterUv.x * 18.0 - time * 8.0),
                           0.0, 1.0);
        color = mix(color, vec3(1.0, 0.72, 0.31), heat * 0.42);
        alpha *= 0.78 + heat * 0.22;
    }
    gl_FragColor = vec4(color, alpha);
}
"""


class RibbonMesh:
    """Fixed-capacity translucent ribbon; only its vertex buffer is rewritten."""

    def __init__(self, parent, name, width=0.26, style=0):
        array = GeomVertexArrayFormat()
        array.addColumn(InternalName.getVertex(), 3,
                        Geom.NT_float32, Geom.C_point)
        array.addColumn(InternalName.getColor(), 4,
                        Geom.NT_float32, Geom.C_color)
        array.addColumn(InternalName.getTexcoord(), 2,
                        Geom.NT_float32, Geom.C_texcoord)
        fmt = GeomVertexFormat.registerFormat(GeomVertexFormat(array))
        self.vertex_count = RIBBON_SAMPLES * 3
        self.vertices = np.zeros((self.vertex_count, 9), dtype=np.float32)
        self.vertex_data = GeomVertexData(name, fmt, Geom.UHStream)
        self.vertex_data.uncleanSetNumRows(self.vertex_count)
        triangles = GeomTriangles(Geom.UHStatic)
        for i in range(RIBBON_SAMPLES - 1):
            a, b = i * 3, (i + 1) * 3
            triangles.addVertices(a, b, b + 1)
            triangles.addVertices(a, b + 1, a + 1)
            triangles.addVertices(a + 1, b + 1, b + 2)
            triangles.addVertices(a + 1, b + 2, a + 2)
        triangles.closePrimitive()
        geom = Geom(self.vertex_data)
        geom.addPrimitive(triangles)
        self.node = GeomNode(name)
        self.node.addGeom(geom)
        self.node.setBounds(OmniBoundingVolume())
        self.path = parent.attachNewNode(self.node)
        self.path.setLightOff(1)
        self.path.setTwoSided(True)
        self.path.setTransparency(TransparencyAttrib.MAlpha)
        self.path.setDepthWrite(False)
        shader = Shader.make(
            Shader.SL_GLSL, WATER_VERTEX_SHADER, WATER_FRAGMENT_SHADER)
        if shader:
            self.path.setShader(shader)
        else:
            self.path.setShaderOff(1)
        self.path.setShaderInput("effectStyle", float(style))
        self.width = width
        self.style = style
        self.path.hide()

    def update(self, points, origin, now, energy=1.0, width_scale=1.0,
               palette=None, alpha_scale=1.0):
        if points is None or len(points) < 2:
            self.path.hide()
            return
        points = np.asarray(points, dtype=np.float32) - origin[None, :]
        delta = np.gradient(points, axis=0)
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-5)
        side = np.stack((-delta[:, 1], delta[:, 0]), axis=1) / length[:, None]
        stationary = np.linalg.norm(delta, axis=1) < 1e-4
        side[stationary] = (1.0, 0.0)
        progress = np.linspace(0.0, 1.0, RIBBON_SAMPLES)
        taper = np.sin(np.pi * (0.08 + progress * 0.92)) ** 0.65
        taper *= np.minimum(1.0, 0.18 + progress * 5.0)
        half_width = self.width * width_scale * taper * (0.8 + 0.35 * energy)
        palette = palette or (
            (0.024, 0.231, 0.349, 0.82),
            (0.031, 0.494, 0.545, 0.58),
            (0.85, 0.98, 1.0, 0.95),
        )
        for i in range(RIBBON_SAMPLES):
            row = i * 3
            left = points[i] + side[i] * half_width[i]
            center = points[i]
            right = points[i] - side[i] * half_width[i]
            for j, pos in enumerate((left, center, right)):
                self.vertices[row + j, 0] = pos[0]
                self.vertices[row + j, 1] = 0.0
                self.vertices[row + j, 2] = pos[1]
                self.vertices[row + j, 7] = progress[i] + now * 0.28
                self.vertices[row + j, 8] = j * 0.5
            self.vertices[row, 3:7] = (
                *palette[0][:3], palette[0][3] * taper[i] * alpha_scale)
            self.vertices[row + 1, 3:7] = (
                *palette[1][:3], palette[1][3] * taper[i] * alpha_scale)
            self.vertices[row + 2, 3:7] = (
                *palette[2][:3], palette[2][3] * taper[i] * alpha_scale)
        memoryview(self.vertex_data.modifyArray(0)).cast("B")[:] = (
            memoryview(self.vertices).cast("B"))
        self.path.setShaderInput("time", float(now))
        self.path.show()


def make_sphere(parent, name, color, scale=0.08, segments=8, rings=6):
    """Create a low-poly UV sphere using generated Panda3D geometry."""
    fmt = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData(name, fmt, Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    colors = GeomVertexWriter(vdata, "color")
    triangles = GeomTriangles(Geom.UHStatic)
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
            triangles.addVertices(a, b, a + 1)
            triangles.addVertices(a + 1, b, b + 1)
    geom = Geom(vdata)
    geom.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geom)
    path = parent.attachNewNode(node)
    path.setScale(scale)
    path.setTwoSided(True)
    path.setLightOff(1)
    path.setTransparency(TransparencyAttrib.MAlpha)
    return path
