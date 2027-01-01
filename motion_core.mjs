export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function wrapAngle(angle) {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

export function angleDelta(from, to) {
  return wrapAngle(to - from);
}

export function dampScalar(current, target, lambda, dt) {
  const safeDt = clamp(dt, 0, 0.05);
  return current + (target - current) * (1 - Math.exp(-lambda * safeDt));
}

/**
 * Sample a smooth Catmull-Rom spline through 3D control points.
 * Accepts arrays of {x, y, z} objects and returns `segments + 1` points.
 */
export function sampleCatmullRom(points, segments = 48, tension = 0.5) {
  const n = points.length;
  if (n === 0) return [];
  if (n === 1) {
    return Array.from({ length: segments + 1 }, () => ({
      x: points[0].x, y: points[0].y, z: points[0].z
    }));
  }
  const out = new Array(segments + 1);
  for (let s = 0; s <= segments; s++) {
    const tGlobal = (s / segments) * (n - 1);
    const i1 = Math.min(Math.floor(tGlobal), n - 2);
    const t = tGlobal - i1;
    const i0 = Math.max(0, i1 - 1);
    const i2 = Math.min(n - 1, i1 + 1);
    const i3 = Math.min(n - 1, i1 + 2);
    const p0 = points[i0], p1 = points[i1], p2 = points[i2], p3 = points[i3];
    const t2 = t * t;
    const t3 = t2 * t;
    const s1 = tension;
    const evalAxis = (v0, v1, v2, v3) => {
      const m1 = s1 * (v2 - v0);
      const m2 = s1 * (v3 - v1);
      return (2 * t3 - 3 * t2 + 1) * v1 +
        (t3 - 2 * t2 + t) * m1 +
        (-2 * t3 + 3 * t2) * v2 +
        (t3 - t2) * m2;
    };
    out[s] = {
      x: evalAxis(p0.x, p1.x, p2.x, p3.x),
      y: evalAxis(p0.y, p1.y, p2.y, p3.y),
      z: evalAxis(p0.z, p1.z, p2.z, p3.z)
    };
  }
  return out;
}

function writeVector(target, x, y, z) {
  if (typeof target.set === "function") target.set(x, y, z);
  else { target.x = x; target.y = y; target.z = z; }
}

/** Fill caller-owned parallel-transport frame buffers without per-frame allocations. */
export function computeParallelTransportFramesInto(points, tangents, normals, binormals, initialUp = { x: 0, y: 0, z: 1 }) {
  const count = points.length;
  if (tangents.length < count || normals.length < count || binormals.length < count) {
    throw new RangeError("Frame output buffers must match the point count.");
  }
  if (!count) return 0;

  for (let i = 0; i < count; i++) {
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(count - 1, i + 1)];
    let x = next.x - prev.x, y = next.y - prev.y, z = next.z - prev.z;
    let length = Math.hypot(x, y, z);
    if (length < 1e-6) {
      if (i > 0) { x = tangents[i - 1].x; y = tangents[i - 1].y; z = tangents[i - 1].z; }
      else { x = 1; y = 0; z = 0; }
      length = Math.max(Math.hypot(x, y, z), 1e-6);
    }
    writeVector(tangents[i], x / length, y / length, z / length);
  }

  const t0 = tangents[0];
  let rx = initialUp.x, ry = initialUp.y, rz = initialUp.z;
  if (Math.abs(t0.x * rx + t0.y * ry + t0.z * rz) > 0.92) {
    if (Math.abs(t0.y) < 0.9) { rx = 0; ry = 1; rz = 0; }
    else { rx = 1; ry = 0; rz = 0; }
  }
  let bx = t0.y * rz - t0.z * ry;
  let by = t0.z * rx - t0.x * rz;
  let bz = t0.x * ry - t0.y * rx;
  let length = Math.hypot(bx, by, bz);
  if (length < 1e-6) { bx = 0; by = 1; bz = 0; length = 1; }
  bx /= length; by /= length; bz /= length;
  writeVector(binormals[0], bx, by, bz);

  let nx = by * t0.z - bz * t0.y;
  let ny = bz * t0.x - bx * t0.z;
  let nz = bx * t0.y - by * t0.x;
  length = Math.hypot(nx, ny, nz) || 1;
  nx /= length; ny /= length; nz /= length;
  writeVector(normals[0], nx, ny, nz);

  for (let i = 1; i < count; i++) {
    const tp = tangents[i - 1], tc = tangents[i];
    const ax = tp.y * tc.z - tp.z * tc.y;
    const ay = tp.z * tc.x - tp.x * tc.z;
    const az = tp.x * tc.y - tp.y * tc.x;
    const axisLength = Math.hypot(ax, ay, az);
    nx = normals[i - 1].x; ny = normals[i - 1].y; nz = normals[i - 1].z;
    if (axisLength > 1e-6) {
      const kx = ax / axisLength, ky = ay / axisLength, kz = az / axisLength;
      const cosine = clamp(tp.x * tc.x + tp.y * tc.y + tp.z * tc.z, -1, 1);
      const sine = Math.sin(Math.acos(cosine));
      const kDotN = kx * nx + ky * ny + kz * nz;
      const crossX = ky * nz - kz * ny;
      const crossY = kz * nx - kx * nz;
      const crossZ = kx * ny - ky * nx;
      const oldX = nx, oldY = ny, oldZ = nz;
      const oneMinusCosine = 1 - cosine;
      nx = oldX * cosine + crossX * sine + kx * kDotN * oneMinusCosine;
      ny = oldY * cosine + crossY * sine + ky * kDotN * oneMinusCosine;
      nz = oldZ * cosine + crossZ * sine + kz * kDotN * oneMinusCosine;
    }
    const projection = nx * tc.x + ny * tc.y + nz * tc.z;
    nx -= tc.x * projection; ny -= tc.y * projection; nz -= tc.z * projection;
    length = Math.hypot(nx, ny, nz);
    if (length < 1e-6) {
      nx = normals[i - 1].x; ny = normals[i - 1].y; nz = normals[i - 1].z;
      length = Math.max(Math.hypot(nx, ny, nz), 1e-6);
    }
    nx /= length; ny /= length; nz /= length;
    writeVector(normals[i], nx, ny, nz);
    bx = tc.y * nz - tc.z * ny;
    by = tc.z * nx - tc.x * nz;
    bz = tc.x * ny - tc.y * nx;
    length = Math.hypot(bx, by, bz);
    if (length < 1e-6) {
      bx = binormals[i - 1].x; by = binormals[i - 1].y; bz = binormals[i - 1].z;
      length = Math.max(Math.hypot(bx, by, bz), 1e-6);
    }
    writeVector(binormals[i], bx / length, by / length, bz / length);
  }
  return count;
}

/** Allocating convenience wrapper retained for non-hot-path callers. */
export function computeParallelTransportFrames(points, initialUp = { x: 0, y: 0, z: 1 }) {
  const tangents = Array.from({ length: points.length }, () => ({ x: 0, y: 0, z: 0 }));
  const normals = Array.from({ length: points.length }, () => ({ x: 0, y: 0, z: 0 }));
  const binormals = Array.from({ length: points.length }, () => ({ x: 0, y: 0, z: 0 }));
  computeParallelTransportFramesInto(points, tangents, normals, binormals, initialUp);
  return { tangents, normals, binormals };
}

/**
 * Sample a Catmull-Rom curve into preallocated vector-like targets.
 * Unlike getPoints(), this does not allocate a new Vector3 for every sample.
 */
function catmullRomAxis(v0, v1, v2, v3, t, tension) {
  const t2 = t * t, t3 = t2 * t;
  const m1 = tension * (v2 - v0), m2 = tension * (v3 - v1);
  return (2 * t3 - 3 * t2 + 1) * v1 + (t3 - 2 * t2 + t) * m1 +
    (-2 * t3 + 3 * t2) * v2 + (t3 - t2) * m2;
}

export function sampleCatmullRomInto(points, target, tension = 0.5) {
  const n = points.length, m = target.length;
  if (!n || !m) return target;
  if (n === 1) {
    for (let i = 0; i < m; i++) writeVector(target[i], points[0].x, points[0].y, points[0].z);
    return target;
  }
  for (let s = 0; s < m; s++) {
    const tGlobal = (m === 1 ? 0 : s / (m - 1)) * (n - 1);
    const i1 = Math.min(Math.floor(tGlobal), n - 2), t = tGlobal - i1;
    const p0 = points[Math.max(0, i1 - 1)], p1 = points[i1];
    const p2 = points[i1 + 1], p3 = points[Math.min(n - 1, i1 + 2)];
    writeVector(
      target[s],
      catmullRomAxis(p0.x, p1.x, p2.x, p3.x, t, tension),
      catmullRomAxis(p0.y, p1.y, p2.y, p3.y, t, tension),
      catmullRomAxis(p0.z, p1.z, p2.z, p3.z, t, tension)
    );
  }
  return target;
}

/**
 * Hysteretic frame-time controller that adapts render resolution without quality pumping.
 */
export class AdaptiveQualityController {
  constructor(options = {}) {
    this.minScale = options.minScale ?? 0.68;
    this.maxScale = options.maxScale ?? 1;
    this.step = options.step ?? 0.06;
    this.slowThresholdMs = options.slowThresholdMs ?? 20.5;
    this.fastThresholdMs = options.fastThresholdMs ?? 14.8;
    this.downFrames = options.downFrames ?? 42;
    this.upFrames = options.upFrames ?? 150;
    this.emaAlpha = options.emaAlpha ?? 0.08;
    this.scale = this.maxScale;
    this.averageMs = null;
    this.slowFrames = 0;
    this.fastFrames = 0;
  }
  reset(scale = this.maxScale) {
    this.scale = clamp(scale, this.minScale, this.maxScale);
    this.averageMs = null;
    this.slowFrames = 0;
    this.fastFrames = 0;
    return this.scale;
  }
  update(frameMs) {
    if (!Number.isFinite(frameMs) || frameMs <= 0) return this.scale;
    this.averageMs = this.averageMs === null ? frameMs :
      this.averageMs + (frameMs - this.averageMs) * this.emaAlpha;
    if (this.averageMs > this.slowThresholdMs) {
      this.slowFrames++; this.fastFrames = 0;
    } else if (this.averageMs < this.fastThresholdMs) {
      this.fastFrames++; this.slowFrames = 0;
    } else {
      this.slowFrames = 0; this.fastFrames = 0;
    }
    if (this.slowFrames >= this.downFrames && this.scale > this.minScale) {
      this.scale = Math.max(this.minScale, this.scale - this.step);
      this.slowFrames = 0;
    } else if (this.fastFrames >= this.upFrames && this.scale < this.maxScale) {
      this.scale = Math.min(this.maxScale, this.scale + this.step * 0.5);
      this.fastFrames = 0;
    }
    return this.scale;
  }
}

export function coverCrop(sourceAspect, targetAspect) {
  if (!(sourceAspect > 0) || !(targetAspect > 0)) {
    throw new RangeError("Aspect ratios must be positive numbers.");
  }
  if (sourceAspect > targetAspect) {
    const width = targetAspect / sourceAspect;
    return { x: (1 - width) * 0.5, y: 0, width, height: 1 };
  }
  const height = sourceAspect / targetAspect;
  return { x: 0, y: (1 - height) * 0.5, width: 1, height };
}

export function imageToViewport(point, crop, mirrored = true) {
  const sourceX = (point.x - crop.x) / crop.width;
  const sourceY = (point.y - crop.y) / crop.height;
  return {
    x: mirrored ? 1 - sourceX : sourceX,
    y: sourceY
  };
}

export function viewportToWorld(point, depth, camera) {
  const distance = camera.z - depth;
  if (!(distance > camera.near)) {
    throw new RangeError("Anchor depth is behind the camera near plane.");
  }
  const halfHeight = distance * Math.tan(camera.fovRadians * 0.5);
  const halfWidth = halfHeight * camera.aspect;
  return {
    x: (point.x - 0.5) * 2 * halfWidth,
    y: (0.5 - point.y) * 2 * halfHeight,
    z: depth
  };
}

export class OneEuroVectorFilter {
  constructor(dimensions = 3, options = {}) {
    this.dimensions = dimensions;
    this.minCutoff = options.minCutoff ?? 1.35;
    this.beta = options.beta ?? 0.16;
    this.derivativeCutoff = options.derivativeCutoff ?? 1.0;
    this.value = null;
    this.derivative = Array(dimensions).fill(0);
  }

  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / Math.max(dt, 1e-4));
  }

  reset() {
    this.value = null;
    this.derivative.fill(0);
  }

  update(input, dt) {
    if (!Array.isArray(input) || input.length !== this.dimensions ||
        input.some(value => !Number.isFinite(value))) {
      throw new TypeError("Filter input must be a finite numeric vector.");
    }
    const safeDt = clamp(dt, 1 / 240, 0.1);
    if (this.value === null) {
      this.value = [...input];
      return [...this.value];
    }

    const derivativeAlpha = OneEuroVectorFilter.alpha(
      this.derivativeCutoff, safeDt
    );
    for (let i = 0; i < this.dimensions; i++) {
      const rawDerivative = (input[i] - this.value[i]) / safeDt;
      this.derivative[i] += derivativeAlpha *
        (rawDerivative - this.derivative[i]);
      const cutoff = this.minCutoff + this.beta * Math.abs(this.derivative[i]);
      const valueAlpha = OneEuroVectorFilter.alpha(cutoff, safeDt);
      this.value[i] += valueAlpha * (input[i] - this.value[i]);
    }
    return [...this.value];
  }
}

export class RelativePalmDepth {
  constructor(options = {}) {
    this.baseline = null;
    this.adaptation = options.adaptation ?? 0.18;
    this.gain = options.gain ?? 0.72;
    this.limit = options.limit ?? 0.48;
  }

  reset() {
    this.baseline = null;
  }

  update(palmScale, dt) {
    if (!Number.isFinite(palmScale) || palmScale <= 1e-5) return 0;
    if (this.baseline === null) {
      this.baseline = palmScale;
      return 0;
    }
    const ratio = palmScale / this.baseline;
    const depth = clamp(Math.log(ratio) * this.gain, -this.limit, this.limit);
    const alpha = 1 - Math.exp(-Math.max(0, dt) * this.adaptation);
    this.baseline += (palmScale - this.baseline) * alpha;
    return depth;
  }
}

export function springStep(position, velocity, target, dt, frequency = 8.5) {
  const safeDt = clamp(dt, 0, 0.05);
  const omega = 2 * Math.PI * frequency;
  const nextPosition = [...position];
  const nextVelocity = [...velocity];
  for (let i = 0; i < position.length; i++) {
    const acceleration = omega * omega * (target[i] - position[i]) -
      2 * omega * velocity[i];
    nextVelocity[i] += acceleration * safeDt;
    nextPosition[i] += nextVelocity[i] * safeDt;
  }
  return { position: nextPosition, velocity: nextVelocity };
}


/**
 * Predict a short amount ahead to hide the 30 Hz camera / 60 Hz display
 * cadence. The small displacement cap prevents overshoot after abrupt stops.
 */
export function predictPosition(position, velocity, horizon = 0.022, maxOffset = 0.16) {
  if (!Array.isArray(position) || !Array.isArray(velocity) ||
      position.length !== velocity.length ||
      position.some(value => !Number.isFinite(value)) ||
      velocity.some(value => !Number.isFinite(value))) {
    throw new TypeError("Position and velocity must be finite vectors of equal length.");
  }
  const offset = velocity.map(value => value * clamp(horizon, 0, 0.05));
  const length = Math.hypot(...offset);
  const scale = length > maxOffset && length > 0 ? maxOffset / length : 1;
  return position.map((value, index) => value + offset[index] * scale);
}

/**
 * Translate hand motion into a small set of readable elemental-martial-arts
 * cues. Vertical velocity is in world coordinates (negative means down).
 */
export function classifyBendingMove({
  element = "air",
  pinching = false,
  fist = false,
  openPalm = false,
  circularStrength = 0,
  speed = 0,
  verticalVelocity = 0,
  zVelocity = 0,
  twoHandVelocity = 0
} = {}) {
  if (pinching) return "CHARGE";
  if (element === "earth" && fist && verticalVelocity < -2.1) return "SLAM";
  if (circularStrength > 0.42) return "GATHER";
  if (openPalm && speed > 3.1) return "SWEEP";
  if (twoHandVelocity > 1.2) return "EXPAND";
  if (twoHandVelocity < -1.2) return "COMPRESS";
  if (verticalVelocity > 2.0 && !fist) return "LIFT";
  if (zVelocity > 1.05 && speed > 1.6) return "THRUST";
  if (speed > 1.55) return "FLOW";
  if (fist) return "COMPRESS";
  if (openPalm) return "GUARD";
  return "READY";
}
