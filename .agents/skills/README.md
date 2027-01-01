# Project animation skills

Repository-local, source-pinned agent skills for the Avatar 3D browser project. Skills live under `.agents/skills/`.

| Skill | Best use | Pinned upstream |
| --- | --- | --- |
| `create-game-vfx` | Element attacks, spell trails, impacts, particles, cleanup and quality tiers | [MengTo/Skills @ a45892d](https://github.com/MengTo/Skills/tree/a45892d2fdadab75b31fb16abecc02f101b31c43/agent-skills/game-development/create-game-vfx) |
| `threejs-animation` | Procedural/keyframed motion, animation mixers, bones, morph targets and blending | [CloudAI-X/threejs-skills @ 0e18186](https://github.com/CloudAI-X/threejs-skills/tree/0e181866f095b5f06d005133876e926515390d95/skills/threejs-animation) |
| `threejs-geometry` | BufferGeometry, ribbons, custom meshes, points, instancing and geometry performance | [CloudAI-X/threejs-skills @ 0e18186](https://github.com/CloudAI-X/threejs-skills/tree/0e181866f095b5f06d005133876e926515390d95/skills/threejs-geometry) |
| `threejs-shaders` | GLSL materials, vertex deformation, uniforms and shader effects | [CloudAI-X/threejs-skills @ 0e18186](https://github.com/CloudAI-X/threejs-skills/tree/0e181866f095b5f06d005133876e926515390d95/skills/threejs-shaders) |
| `game-visuals` | Lighting, materials, composition, visual hierarchy and renderer trade-offs | [awesome-gamedev-agent-skills @ 70affc7](https://github.com/gamedev-skills/awesome-gamedev-agent-skills/tree/70affc740b0922045f13f673e582c9605b3e7069/skills/disciplines/game-visuals) |
| `optimize-web-animations` | WebGL/RAF frame pacing, resource cleanup, memory risks and browser profiling | [MengTo/Skills @ a45892d](https://github.com/MengTo/Skills/tree/a45892d2fdadab75b31fb16abecc02f101b31c43/agent-skills/codex/optimize-web-animations) |

## Usage

Read the relevant `SKILL.md` before making changes in that domain. Read linked `references/` files when the skill calls for them. These are instructions and documentation only; no upstream install scripts, executable code, models or third-party assets were added.

## Project compatibility

- The browser app is vanilla JavaScript + Three.js, not React Three Fiber. Adapt R3F examples rather than adding React.
- The project loads Three.js `0.188.0`. The CloudAI-X animation, geometry and shader skills target r186; verify version-sensitive APIs against r188 before applying examples.
- Use the existing hand-tracking worker, camera projection, quality tiers and test suite as the source of truth.
- Headless webcam tests are synthetic; they do not prove the effect feels correct on a real webcam.
