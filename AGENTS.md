# Avatar 3D — agent guidance

## Project shape

The browser motion lab is a vanilla JavaScript ES-module app. It loads Three.js `0.188.0`, renders with WebGL 2, and runs MediaPipe Tasks Vision in `vision_worker.js`. The renderer is in `web_vfx3d.js`; camera projection and interaction tracking are in `index.html` and `motion_core.mjs`. This is not React and does not use React Three Fiber.

## Load the local skills

Before changing 3D motion or visual effects, read the relevant skill under `.agents/skills/`:

- Attacks, impacts, spell trails, particles and VFX lifecycle: `.agents/skills/create-game-vfx/SKILL.md`
- Procedural/keyframed motion, timing, AnimationMixer and follow-through: `.agents/skills/threejs-animation/SKILL.md`
- Ribbons, meshes, BufferGeometry, points and instancing: `.agents/skills/threejs-geometry/SKILL.md`
- GLSL materials, vertex deformation and shader-based effects: `.agents/skills/threejs-shaders/SKILL.md`
- Lighting, materials, composition and visual readability: `.agents/skills/game-visuals/SKILL.md`
- Frame pacing, WebGL performance, profiling and resource cleanup: `.agents/skills/optimize-web-animations/SKILL.md`

Read supporting references only when the selected skill points to them. Treat skill examples as guidance, not as authority over the installed code or API version.

## Implementation constraints

- Preserve the hand-tracking worker/render-loop separation. Do not run MediaPipe inference on the render thread.
- Preserve mirrored cover-crop projection and hand/world alignment unless the change specifically targets it and adds regression tests.
- Use vanilla Three.js. Adapt any React hooks or `useFrame` examples rather than introducing React/R3F.
- The Three.js animation/geometry/shader skills are authored against r186; this project loads r188 (`0.188.0`). Verify version-sensitive APIs first.
- Prefer pooled particles and reusable geometry/materials. Avoid allocating geometries, materials or large object graphs every frame.
- Keep motion frame-rate independent, cap large frame deltas, and dispose geometries, materials and textures on teardown.
- Give each element readable anticipation, directional movement, impact/release and follow-through. Preserve the distinct identities of air, water, fire and earth.
- Consider the Performance and Balanced quality modes; do not rely only on particle count, bloom or overdraw to make effects feel stronger.

## Verification

- Run `node --test tests/motion-core.test.mjs` for deterministic motion logic.
- Run the GitHub Actions browser validation for module syntax, WebGL/worker startup and procedural-effect smoke checks.
- Clearly distinguish synthetic/headless tests from real-camera validation. Do not claim real-person gesture quality has been tested unless it has.
