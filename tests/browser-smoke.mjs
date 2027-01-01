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
