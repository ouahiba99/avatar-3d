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

/**
 * Compute twist-free parallel transport (Bishop) frames along a 3D polyline.
 * Returns { tangents, normals, binormals } of equal length to `points`.
 * Eliminates the sudden 180-degree flips of naive cross-product frames.
 */
export function computeParallelTransportFrames(points, initialUp = { x: 0, y: 0, z: 1 }) {
  const n = points.length;
  const tangents = new Array(n);
  const normals = new Array(n);
  const binormals = new Array(n);
  if (n === 0) return { tangents, normals, binormals };

  const normalize = (x, y, z, fallback = { x: 1, y: 0, z: 0 }) => {
    const len = Math.hypot(x, y, z);
    if (len < 1e-6) return { ...fallback };
    return { x: x / len, y: y / len, z: z / len };
  };
  const cross = (a, b) => ({
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x
  });
  const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;

  for (let i = 0; i < n; i++) {
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(n - 1, i + 1)];
    tangents[i] = normalize(
      next.x - prev.x,
      next.y - prev.y,
      next.z - prev.z,
      i > 0 ? tangents[i - 1] : { x: 1, y: 0, z: 0 }
    );
  }

  // Initial normal perpendicular to tangent[0]
  const t0 = tangents[0];
  let ref = initialUp;
  if (Math.abs(dot(t0, ref)) > 0.92) {
    ref = Math.abs(t0.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
  }
  const b0 = cross(t0, ref);
  binormals[0] = normalize(b0.x, b0.y, b0.z, { x: 0, y: 1, z: 0 });
  const n0 = cross(binormals[0], t0);
  normals[0] = normalize(n0.x, n0.y, n0.z, { x: 0, y: 0, z: 1 });

  // Rodrigues parallel transport from tangent[i-1] to tangent[i]
  for (let i = 1; i < n; i++) {
    const tPrev = tangents[i - 1];
    const tCurr = tangents[i];
    const axis = cross(tPrev, tCurr);
    const axisLen = Math.hypot(axis.x, axis.y, axis.z);
    let nx = normals[i - 1].x;
    let ny = normals[i - 1].y;
    let nz = normals[i - 1].z;
    if (axisLen > 1e-6) {
      const k = { x: axis.x / axisLen, y: axis.y / axisLen, z: axis.z / axisLen };
      const cosA = clamp(dot(tPrev, tCurr), -1, 1);
      const angle = Math.acos(cosA);
      const sinA = Math.sin(angle);
      const kDotN = k.x * nx + k.y * ny + k.z * nz;
      const kCrossN = cross(k, { x: nx, y: ny, z: nz });
      nx = nx * cosA + kCrossN.x * sinA + k.x * kDotN * (1 - cosA);
      ny = ny * cosA + kCrossN.y * sinA + k.y * kDotN * (1 - cosA);
      nz = nz * cosA + kCrossN.z * sinA + k.z * kDotN * (1 - cosA);
    }
    // Re-orthogonalize against tCurr to eliminate drift
    const proj = nx * tCurr.x + ny * tCurr.y + nz * tCurr.z;
    normals[i] = normalize(
      nx - tCurr.x * proj,
      ny - tCurr.y * proj,
      nz - tCurr.z * proj,
      normals[i - 1]
    );
    const bi = cross(tCurr, normals[i]);
    binormals[i] = normalize(bi.x, bi.y, bi.z, binormals[i - 1]);
  }

  return { tangents, normals, binormals };
}

/**
 * Sample a Catmull-Rom curve into preallocated vector-like targets.
 * Unlike getPoints(), this does not allocate a new Vector3 for every sample.
 */
export function sampleCatmullRomInto(points, target, tension = 0.5) {
  const n = points.length;
  const m = target.length;
  if (!n || !m) return target;

  const write = (out, x, y, z) => {
    if (typeof out.set === "function") out.set(x, y, z);
    else { out.x = x; out.y = y; out.z = z; }
  };
  if (n === 1) {
    for (let i = 0; i < m; i++) write(target[i], points[0].x, points[0].y, points[0].z);
    return target;
  }

  const evalAxis = (v0, v1, v2, v3, t) => {
    const t2 = t * t, t3 = t2 * t;
    const m1 = tension * (v2 - v0);
    const m2 = tension * (v3 - v1);
    return (2 * t3 - 3 * t2 + 1) * v1 +
      (t3 - 2 * t2 + t) * m1 +
      (-2 * t3 + 3 * t2) * v2 +
      (t3 - t2) * m2;
  };

  for (let s = 0; s < m; s++) {
    const tGlobal = (m === 1 ? 0 : s / (m - 1)) * (n - 1);
    const i1 = Math.min(Math.floor(tGlobal), n - 2);
    const t = tGlobal - i1;
    const p0 = points[Math.max(0, i1 - 1)];
    const p1 = points[i1];
    const p2 = points[i1 + 1];
    const p3 = points[Math.min(n - 1, i1 + 2)];
    write(
      target[s],
      evalAxis(p0.x, p1.x, p2.x, p3.x, t),
      evalAxis(p0.y, p1.y, p2.y, p3.y, t),
      evalAxis(p0.z, p1.z, p2.z, p3.z, t)
    );
  }
  return target;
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
