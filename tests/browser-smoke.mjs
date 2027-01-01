import assert from "node:assert/strict";
import { chromium } from "playwright";

const browser = await chromium.launch({
  headless: true,
  args: [
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--use-gl=angle",
    "--use-angle=swiftshader"
  ]
});

const pageErrors = [];
const page = await browser.newPage({
  permissions: ["camera"],
  viewport: { width: 1440, height: 900 }
});

page.on("pageerror", error => pageErrors.push(error.message));

try {
  await page.goto("http://127.0.0.1:4173/", { waitUntil: "domcontentloaded" });
  assert.match(await page.title(), /Avatar 3D/);

  await page.locator("#startBtn").click();
  await page.waitForFunction(
    () => document.querySelector("#statusText")?.textContent === "CAMERA LIVE",
    { timeout: 90000 }
  );
  await page.waitForFunction(
    () => document.querySelector("#trackerMode")?.textContent.includes("WORKER"),
    { timeout: 5000 }
  );

  const diagnostics = await page.evaluate(() => ({
    engine: document.querySelector("#engineStatus")?.textContent,
    tracker: document.querySelector("#trackerMode")?.textContent,
    hasWebGL2: Boolean(document.querySelector("#stage")?.getContext("webgl2")),
    hasWorker: typeof Worker !== "undefined",
    handCount: document.querySelector("#handCount")?.textContent
  }));

  assert.match(diagnostics.engine, /THREE\.JS WEBGL LIVE/);
  assert.ok(diagnostics.hasWebGL2, "Three.js stage must have a WebGL2 context");
  assert.ok(diagnostics.hasWorker, "Browser must support the vision worker");
  assert.match(diagnostics.tracker, /WORKER/);
  assert.equal(diagnostics.handCount, "0 / 2");

  // Exercise the actual Three.js effects with deterministic synthetic hands.
  // This catches broken dynamic ribbons, earth launch paths and the two-hand
  // energy conduit even though CI's fake webcam contains no real hand.
  const interaction = await page.evaluate(async () => {
    const [THREE, module] = await Promise.all([
      import("https://cdn.jsdelivr.net/npm/three@0.188.0/build/three.module.js"),
      import("./web_vfx3d.js")
    ]);
    const host = document.createElement("div");
    host.style.cssText = "position:fixed;left:-2000px;top:0;width:800px;height:450px";
    const canvas = document.createElement("canvas");
    host.append(canvas);
    document.body.append(host);

    const stage = new module.ElementalStage(canvas, "low");
    const makeHand = (id, offset = 0) => ({
      id,
      position: new THREE.Vector3(offset, 0.15, 0.3),
      velocity: new THREE.Vector3(2.5, 1.4, 0.2),
      speed: 3.1,
      angle: 0.3,
      angularVelocity: 1.1,
      normal: new THREE.Vector3(0.1, 0.2, 0.95),
      direction: new THREE.Vector3(0.82, 0.52, 0.12).normalize(),
      circularStrength: 0.72,
      circularDirection: -1,
      armExtension: 0.65,
      torsoLean: 0.12,
      stance: 0.4,
      bodyDrive: 0.7,
      charge: 0.68,
      pinching: true,
      fist: false,
      openPalm: true,
      castEvent: false,
      castStrength: 0.8,
      castStyle: "release",
      motionTrail: Array.from({ length: 12 }, (_, i) =>
        new THREE.Vector3(offset - 0.9 + i * 0.16, Math.sin(i * 0.34) * 0.22, 0.18)
      )
    });
    const hand = makeHand(91);
    for (const [index, element] of ["air", "water", "fire", "earth"].entries()) {
      hand.castEvent = element === "earth";
      hand.castStyle = "slam";
      stage.update([hand], element, 1 / 60, 2 + index / 60);
      stage.render();
    }
    const effect = stage.effects.get(91);
    const trailValues = effect.motionTrailCore.geometry.getAttribute("position").array;
    const trailVisible = effect.motionTrailCore.visible;
    const trailFinite = Array.from(trailValues).every(Number.isFinite);
    const earthLaunch = effect.rocks.some(rock => rock.launched);

    const second = makeHand(92, 1.15);
    hand.castEvent = false;
    stage.update([hand, second], "water", 1 / 60, 2.1);
    stage.render();
    const conduitVisible = stage.pairGroup.visible &&
      stage.pairBeam.geometry.getAttribute("position").array.some(value => Math.abs(value) > 1e-5);

    const result = {
      effectsCreated: stage.effects.size,
      trailVisible,
      trailFinite,
      earthLaunch,
      conduitVisible,
      instancedDroplets: effect.waterDroplets?.isInstancedMesh === true,
      diagnostics: stage.getDiagnostics()
    };
    stage.dispose();
    host.remove();
    return result;
  });

  assert.equal(interaction.effectsCreated, 2);
  assert.ok(interaction.trailVisible, "hand movement should create a visible path ribbon");
  assert.ok(interaction.trailFinite, "path ribbon vertices must remain finite");
  assert.ok(interaction.earthLaunch, "Earth slam should launch the stone meshes");
  assert.ok(interaction.conduitVisible, "two hands should draw an energy conduit");
  assert.ok(interaction.instancedDroplets, "water droplets should use InstancedMesh batching");
  assert.ok(interaction.diagnostics.drawCalls > 0, "renderer diagnostics should expose draw calls");
  assert.ok(interaction.diagnostics.triangles > 0, "renderer diagnostics should expose triangle count");

  await page.waitForTimeout(1500);
  await page.locator("#stopBtn").click();
  await page.waitForFunction(
    () => document.querySelector("#statusText")?.textContent === "SYSTEM IDLE"
  );

  assert.deepEqual(pageErrors, [], "Browser page must not throw runtime errors");
  process.stdout.write(JSON.stringify({ ok: true, diagnostics }, null, 2) + "\n");
} catch (error) {
  const state = await page.evaluate(() => ({
    status: document.querySelector("#statusText")?.textContent,
    tracker: document.querySelector("#trackerMode")?.textContent,
    engine: document.querySelector("#engineStatus")?.textContent,
    trackingText: document.querySelector("#trackingText")?.textContent
  })).catch(() => ({}));
  process.stderr.write(JSON.stringify({ state, pageErrors }, null, 2) + "\n");
  throw error;
} finally {
  await browser.close();
}
