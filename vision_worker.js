// MediaPipe's classic bundle is required here: its WASM loader uses importScripts,
// which is not available inside an ES-module worker.
importScripts("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.js");
const { FilesetResolver, HandLandmarker, PoseLandmarker } = self.Vision || {};

let handLandmarker = null;
let poseLandmarker = null;
let poseCache = null;
let lastPoseTimestamp = -Infinity;
let lastFrameTimestamp = 0;
let initialized = false;

async function initialize(options) {
  const vision = await FilesetResolver.forVisionTasks(options.wasmBase);
  const handOptions = {
    baseOptions: {
      modelAssetPath: options.handModel,
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.58,
    minHandPresenceConfidence: 0.52,
    minTrackingConfidence: 0.55
  };

  let delegate = "GPU";
  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, handOptions);
  } catch (gpuError) {
    console.warn("Worker GPU delegate unavailable; falling back to CPU/WASM.", gpuError);
    delegate = "CPU";
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      ...handOptions,
      baseOptions: {
        modelAssetPath: options.handModel,
        delegate: "CPU"
      }
    });
  }

  let body = false;
  try {
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: options.poseModel,
        delegate: "CPU"
      },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.48,
      minPosePresenceConfidence: 0.42,
      minTrackingConfidence: 0.48,
      outputSegmentationMasks: false
    });
    body = true;
  } catch (error) {
    poseLandmarker = null;
    console.warn("Pose Landmarker unavailable; continuing with hands only.", error);
  }

  initialized = true;
  self.postMessage({
    type: "READY",
    delegate,
    body
  });
}

function processFrame(bitmap, timestamp) {
  if (!initialized || !handLandmarker) {
    bitmap.close();
    return;
  }
  const frameTime = Math.max(Number(timestamp) || 0, lastFrameTimestamp + 1);
  lastFrameTimestamp = frameTime;
  try {
    const hands = handLandmarker.detectForVideo(bitmap, frameTime);
    let poseUpdated = false;
    if (poseLandmarker && frameTime - lastPoseTimestamp >= 120) {
      try {
        poseCache = poseLandmarker.detectForVideo(bitmap, frameTime);
        lastPoseTimestamp = frameTime;
        poseUpdated = true;
      } catch (error) {
        console.warn("Pose inference failed for this frame.", error);
      }
    }

    self.postMessage({
      type: "RESULT",
      timestamp: frameTime,
      hands: {
        landmarks: hands.landmarks || [],
        worldLandmarks: hands.worldLandmarks || [],
        handednesses: hands.handednesses || hands.handedness || []
      },
      pose: poseCache ? {
        landmarks: poseCache.landmarks || []
      } : null,
      poseTimestamp: lastPoseTimestamp,
      poseUpdated
    });
  } catch (error) {
    self.postMessage({
      type: "FRAME_ERROR",
      timestamp: frameTime,
      message: error instanceof Error ? error.message : String(error)
    });
  } finally {
    bitmap.close();
  }
}

self.onmessage = async event => {
  const data = event.data || {};
  if (data.type === "INIT") {
    try {
      await initialize(data);
    } catch (error) {
      self.postMessage({
        type: "INIT_ERROR",
        message: error instanceof Error ? error.message : String(error)
      });
    }
    return;
  }
  if (data.type === "FRAME") {
    processFrame(data.bitmap, data.timestamp);
    return;
  }
  if (data.type === "DISPOSE") {
    try { handLandmarker?.close(); } catch {}
    try { poseLandmarker?.close(); } catch {}
    handLandmarker = null;
    poseLandmarker = null;
    poseCache = null;
    initialized = false;
    self.close();
  }
};
