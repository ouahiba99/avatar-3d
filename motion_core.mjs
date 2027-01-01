export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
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
  verticalVelocity = 0
} = {}) {
  if (pinching) return "CHARGE";
  if (element === "earth" && fist && verticalVelocity < -2.1) return "SLAM";
  if (circularStrength > 0.42) return "GATHER";
  if (openPalm && speed > 3.1) return "SWEEP";
  if (speed > 1.55) return "FLOW";
  if (fist) return "COMPRESS";
  if (openPalm) return "GUARD";
  return "READY";
}
