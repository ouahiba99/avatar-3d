import test from "node:test";
import assert from "node:assert/strict";
import {
  coverCrop,
  imageToViewport,
  viewportToWorld,
  OneEuroVectorFilter,
  RelativePalmDepth,
  predictPosition,
  classifyBendingMove
} from "../motion_core.mjs";

const close = (actual, expected, tolerance = 1e-6) => {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    "expected " + actual + " to be within " + tolerance + " of " + expected
  );
};

test("cover-crop mapping matches a 4:3 camera inside a 16:9 stage", () => {
  const crop = coverCrop(4 / 3, 16 / 9);
  close(crop.y, 0.125);
  close(crop.height, 0.75);
  close(imageToViewport({ x: 0.5, y: 0.125 }, crop).x, 0.5);
  close(imageToViewport({ x: 0.5, y: 0.125 }, crop).y, 0);
  close(imageToViewport({ x: 0.5, y: 0.5 }, crop).y, 0.5);
  close(imageToViewport({ x: 0.5, y: 0.875 }, crop).y, 1);
});

test("cover-crop mapping mirrors the same horizontal crop as the rendered webcam", () => {
  const crop = coverCrop(16 / 9, 4 / 3);
  close(crop.x, 0.125);
  close(crop.width, 0.75);
  close(imageToViewport({ x: 0.125, y: 0.5 }, crop).x, 1);
  close(imageToViewport({ x: 0.875, y: 0.5 }, crop).x, 0);
  close(imageToViewport({ x: 0.5, y: 0.5 }, crop).x, 0.5);
});

test("viewport-to-world uses the correct camera handedness and perspective", () => {
  const camera = {
    z: 18,
    near: 0.1,
    aspect: 16 / 9,
    fovRadians: 34 * Math.PI / 180
  };
  const left = viewportToWorld({ x: 0.25, y: 0.5 }, 0.4, camera);
  const right = viewportToWorld({ x: 0.75, y: 0.5 }, 0.4, camera);
  const top = viewportToWorld({ x: 0.5, y: 0.25 }, 0.4, camera);
  assert.ok(left.x < 0, "screen-left must map to negative world X");
  assert.ok(right.x > 0, "screen-right must map to positive world X");
  assert.ok(top.y > 0, "screen-top must map to positive world Y");
  close(left.x, -right.x);
  close(top.y, -viewportToWorld({ x: 0.5, y: 0.75 }, 0.4, camera).y);
  assert.ok(
    Math.abs(viewportToWorld({ x: 0.75, y: 0.5 }, 1.2, camera).x) <
    Math.abs(right.x),
    "a nearer hand must use the smaller perspective frustum"
  );
});

test("One Euro filtering suppresses stationary landmark jitter", () => {
  const filter = new OneEuroVectorFilter(2, {
    minCutoff: 1.15,
    beta: 0.12,
    derivativeCutoff: 1.0
  });
  const raw = [];
  const filtered = [];
  for (let i = 0; i < 420; i++) {
    const t = i / 60;
    const noise = 0.008 * Math.sin(i * 2.31) + 0.004 * Math.sin(i * 0.73);
    const sample = [0.5 + noise, 0.5 - noise * 0.7];
    const value = filter.update(sample, 1 / 60);
    if (i > 60) {
      raw.push(sample[0] - 0.5);
      filtered.push(value[0] - 0.5);
    }
  }
  const rms = values => Math.sqrt(values.reduce((sum, v) => sum + v * v, 0) / values.length);
  assert.ok(
    rms(filtered) < rms(raw) * 0.58,
    "jitter RMS should fall materially; raw=" + rms(raw) + ", filtered=" + rms(filtered)
  );
});

test("One Euro filter follows a deliberate sweep without excessive lag", () => {
  const filter = new OneEuroVectorFilter(1, {
    minCutoff: 1.35,
    beta: 0.16,
    derivativeCutoff: 1.0
  });
  let output = 0;
  for (let i = 0; i <= 90; i++) {
    output = filter.update([i / 90], 1 / 30)[0];
  }
  assert.ok(output > 0.93, "end position should track the sweep, got " + output);
  assert.ok(output <= 1);
});

test("the filter is time-based and behaves consistently at 30 and 60 Hz", () => {
  function run(hz) {
    const filter = new OneEuroVectorFilter(1);
    let value = 0;
    const frames = hz * 1.6;
    for (let i = 0; i <= frames; i++) {
      const t = i / hz;
      const target = 0.5 + 0.22 * Math.sin(t * Math.PI * 1.25);
      value = filter.update([target], 1 / hz)[0];
    }
    return value;
  }
  close(run(30), run(60), 0.025);
});

test("relative palm-size depth is bounded and does not mistake local world Z for camera Z", () => {
  const depth = new RelativePalmDepth({ adaptation: 0.08 });
  close(depth.update(0.16, 1 / 30), 0);
  const closer = depth.update(0.22, 1 / 30);
  const farther = depth.update(0.12, 1 / 30);
  assert.ok(closer > 0);
  assert.ok(farther < 0);
  assert.ok(Math.abs(depth.update(10, 1 / 30)) <= 0.48);
});


test("render prediction bridges camera inference cadence with a bounded lead", () => {
  const current = [1, 2, 0];
  const velocity = [2, -1, 0.5];
  const predicted = predictPosition(current, velocity, 0.022, 0.16);
  close(predicted[0], 1.044);
  close(predicted[1], 1.978);
  close(predicted[2], 0.011);
  const bounded = predictPosition([0, 0, 0], [50, 50, 0], 0.05, 0.1);
  close(Math.hypot(...bounded), 0.1, 1e-6);
});


test("bending move cues distinguish charge, gather, sweep and earth slam", () => {
  assert.equal(classifyBendingMove({ pinching: true, fist: true }), "CHARGE");
  assert.equal(classifyBendingMove({ circularStrength: 0.7, speed: 2 }), "GATHER");
  assert.equal(classifyBendingMove({ openPalm: true, speed: 4.2 }), "SWEEP");
  assert.equal(classifyBendingMove({
    element: "earth", fist: true, verticalVelocity: -3.1
  }), "SLAM");
  assert.equal(classifyBendingMove({
    element: "fire", fist: true, verticalVelocity: -3.1
  }), "COMPRESS");
  assert.equal(classifyBendingMove({ openPalm: true }), "GUARD");
});
