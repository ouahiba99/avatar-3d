# Avatar 3D

Real-time webcam-driven elemental VFX, controlled by human movement.

Avatar 3D has two experiences:

- **Browser Motion Lab** — a WebGL 3D scene powered by Three.js and MediaPipe Tasks Vision.
- **Desktop renderer** — the original Python + Panda3D application with procedural 3D effects.

## Browser Motion Lab

**[Launch the live demo](https://ouahiba99.github.io/avatar-3d/)**

The browser build renders real 3D geometry, physically based water materials, layered flame ribbons, dynamic vortex meshes, lit instanced 3D particles and inertial rock meshes over a perspective-matched live camera feed. It is not a 2D canvas filter. Hand anchors use crop-aware camera projection and one adaptive filter; elemental energy responds to measured movement, circular travel and release impulses.

### Motion model

The browser pipeline combines MediaPipe hand landmarks with an optional Pose Landmarker pass:

- Track up to two hands with handedness and 21 hand landmarks per hand.
- Use normalized landmarks for screen placement, map them through the exact mirrored cover-crop rectangle, and use a bounded apparent-palm-size cue for relative depth. MediaPipe hand-world landmarks remain local to the hand and are not misused as camera-space Z.
- Apply a time-based One Euro vector filter, stable track IDs, acceleration estimates and angular motion. MediaPipe inference runs in a worker so hand/body model execution does not block the WebGL render loop.
- Recognize pinch/hold/release, open-palm expansion, fist compression, fast sweeps and circular hand paths.
- When the upper body is visible, estimate shoulder/elbow/wrist extension, torso lean and knee bend. These cues alter water reach, fire projection, air-ring tilt and earth grounding; when the pose model is unavailable or the body is cropped, hand-only control remains active.
- Blend two hands into a shared energy conduit.

The visual direction is inspired by the expressive elemental martial-arts choreography of **Avatar: The Last Airbender**: readable forms, committed weight shifts, circular gathering, and decisive releases. The implementation remains original procedural VFX; it does not use show footage, characters, music, textures, or copied animation.

Every hand now leaves a smoothed world-space ribbon that follows the actual wrist path. Its width and intensity react to speed and charge, and the ribbon disappears cleanly when tracking is lost. Two-hand mode draws a curved energy conduit between palms rather than only placing an orb between them.

The effects intentionally use distinct motion languages:

| Element | Motion design |
| --- | --- |
| Air | Counter-rotating vortices, curved stream ribbons, lift and circular gathering |
| Water | Spring-following flow, helical ribbon, specular highlight, orb and momentum-driven splash |
| Fire | Layered tapered flame tongues, high-frequency turbulence, impulse growth and embers |
| Earth | Faceted low-poly stone, grounded orbit, rotational inertia and ballistic launch |

### Browser controls

| Input | Action |
| --- | --- |
| 1 | Air |
| 2 | Water |
| 3 | Fire |
| 4 | Earth |
| Space | Cast / release energy |
| R | Reset effects |
| Calibrate hand depth | Calibrate tracking button |
| Pinch and hold | Charge |
| Release pinch | Cast |
| Open palm | Expand the field |
| Closed fist | Compress the field |
| Circular hand path | Gather / accelerate a vortex; the detected turn direction controls the spin |
| Fast open-palm sweep | Send a directional gust, current, or flame |
| Downward closed-fist motion with Earth selected | Raise a ground pulse and launch stone |
| Two visible hands | Form a live curved energy conduit between palms |
| Space / Cast button | Trigger a manual release |

The stage provides Performance, Balanced and Cinematic quality settings, with an optional hysteretic adaptive render-scale controller that trades resolution for frame pacing when the device is overloaded. Live diagnostics expose FPS, draw calls, triangle count and adaptive render scale. Hand-depth calibration can reset the relative palm-size baseline without restarting the camera. Water droplets are rendered as an instanced batch; ribbon frames and spline samples use reusable buffers to keep the render hot path allocation-light. A live energy meter shows pinch charge, while the active-form label reports moves such as CHARGE, GATHER, SWEEP and Earth-only SLAM. Hand tracking tries the GPU delegate first and falls back to CPU/WASM when unavailable. Both hand and optional pose inference run in a dedicated worker; pose tracking has a hand-only fallback. Node-based regression tests exercise the camera crop/mirror transform, perspective projection, landmark-jitter suppression, deliberate sweep response and frame-rate consistency.

### Run locally

Serve the repository over localhost (camera APIs do not work from an ordinary file URL):

    python3 -m http.server 8000

Then open http://localhost:8000 in a modern browser with WebGL 2 support.

The browser loads:
- Three.js from jsDelivr.
- MediaPipe Tasks Vision JavaScript/WASM from jsDelivr.
- The public MediaPipe Hand Landmarker and Pose Landmarker model files from Google's model hosting.

Camera frames are processed in the browser. This page does not upload or record the webcam stream. Network access is required to download the libraries and model files. Camera access requires HTTPS or localhost.

> **Performance note:** Body pose inference is a separate, lower-rate pass. For best results, keep the shoulders and elbows visible; show the knees too when you want stance-driven Earth movement. A cropped webcam view still supports hand-only control.

## TouchDesigner cinematic fire

An optional TouchDesigner renderer receives live hand motion through a local WebSocket-to-OSC bridge. The cinematic Script TOP builds layered turbulent flame tongues, a temperature-ramped core, smoke wisps, glow and persistent embers. The browser keeps ownership of the webcam and the Three.js renderer remains available as a fallback.

See [TouchDesigner setup, rebuild and performance notes](touchdesigner/README.md). The bridge protocol remains local to the Mac and unchanged.

## Desktop renderer

Run the Python + Panda3D application:

    python -m pip install -r requirements.txt
    python avatar_3d.py

Desktop controls: 1 Fire · 2 Water · 3 Earth · 4 Air · Space cast · R reset · D debug · Q / Esc quit.

Pinch to charge and release to cast; open palm expands effects; fist compresses them. The on-screen selector switches elements and cycles Low/Medium/High quality.

### Desktop modules

- avatar_3d.py — webcam capture, MediaPipe tracking, 3D scene and per-hand effect dispatch.
- hand_interaction.py — debounced pinch, fist, open-palm and release-cast state.
- air_effect.py — spiral air crescents and motes.
- water_effect.py — spring-driven water ribbon, orbiting gather, launch and droplets.
- fire_effect.py — layered flame ribbons, embers and smoke.
- earth_effect.py — inertial, faceted rocks and launch behaviour.
- effect_common.py — One Euro filtering, Catmull–Rom paths, procedural ribbon geometry and shader.
- element_particles.py — procedurally generated soft particles using Panda3D's CPU particle API.
- elemental_ui.py — element selector, charge/status HUD and debug overlay.
- performance_manager.py — FPS estimate and Low/Medium/High particle density.

## Design references and third-party resources

The project uses upstream tools and public model assets; the elemental effects and geometry in this repository are procedurally generated rather than copied from a show or a third-party VFX pack.

- [Three.js documentation](https://threejs.org/docs/) — WebGL scene graph, physically based materials, dynamic BufferGeometry and custom shader materials. Three.js is distributed under the MIT License.
- [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) — 21 image-space and world-space hand landmarks and handedness.
- [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) — 33 body landmarks in image and world coordinates.
- [MediaPipe Holistic Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker) — reference for combined face, pose and hand tracking; the current browser implementation keeps high-detail hand tracking and optional pose inference as separate tasks.
- [Panda3D particle examples](https://github.com/hpoggie/panda3d-particles) — configuration reference for the desktop particle layers. No upstream source files or textures are copied.
- [Panda3D GPU particle prototype](https://github.com/wezu/p3d_gpu_particle) — investigated as an alternative; the desktop app keeps the built-in CPU particle API for compatibility with its current OpenGL context.

The project does not use, bundle or claim ownership of Avatar: The Last Airbender characters, music, clips, textures or proprietary animation. The movement language is an original elemental martial-arts-inspired interpretation.

## Deployment

GitHub Actions deploys the browser app when index.html, web_vfx3d.js or this README changes on main. The published Pages artifact contains only index.html and web_vfx3d.js; the desktop Python sources remain in the GitHub repository. Set the repository's **Settings → Pages → Build and deployment → Source** to **GitHub Actions** before the first deployment.
