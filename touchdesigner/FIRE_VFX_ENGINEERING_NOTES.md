# Firebending VFX engineering notes

This document records the external graphics references used to guide the TouchDesigner fire renderer. The implementation is original project code; these sources informed the rendering and validation approach.

## Applied techniques

| Reference technique | Applied in Avatar 3D |
| --- | --- |
| Multi-octave FBM with rotated domain | Five-octave noise with inter-octave rotation to reduce obvious axis-aligned structure. |
| Domain warping / advection | Independent low- and high-frequency noise bands deform the flame centerline and erode the silhouette. |
| Temperature-based shading | Ember edge → orange body → gold → white-hot core. |
| Bounded, time-cycled particles | Sparse ember cells with stable IDs, continuous upward drift, soft birth/death, and a local hand-space mask. |
| Volumetric compositing principles | Separate dense flame, subtle halo, smoke and sparks; avoid using the broad glow as the dominant alpha silhouette. |
| VFX readability and lifecycle | Gesture effects have distinct meanings: charge orb, open-palm shield, directional cast, and circular spiral. |

## TouchDesigner compatibility

The shader targets the current TouchDesigner GLSL TOP / Vulkan GLSL workflow. The TOP supplies vector uniforms and built-in output information; TDOutputSwizzle() is applied to the final output. The CI compiler test stubs only the TouchDesigner-provided declarations so it can validate the embedded pixel shader as GLSL 4.60. It does not emulate TouchDesigner operator creation, CHOP channel evaluation, the Vulkan driver, or compositing settings.

## References

- [Derivative: Write a GLSL TOP](https://docs.derivative.ca/Write_a_GLSL_TOP) — pixel-shader structure, built-in uniforms and vector-uniform binding.
- [Derivative: GLSL TOP](https://docs.derivative.ca/GLSL_TOP) — TOP parameter pages, including vectors and CHOP uniform arrays.
- [Derivative: Debugging crashes triggered by GLSL errors](https://docs.derivative.ca/Debugging_crashes_triggered_by_GLSL_errors) — Vulkan shader safety considerations.
- [MiniMax shader-dev](https://github.com/MiniMax-AI/skills) — procedural noise, volumetric rendering, particles, compositing and anti-aliasing techniques.
- [Meng To create-game-vfx](https://github.com/MengTo/Skills) — effect readability, performance budgets, spawn caps, lifecycle and validation practices.
- [CloudAI-X Three.js shaders](https://github.com/CloudAI-X/threejs-skills) — shader uniform and rendering conventions; used as a cross-check, not as a TouchDesigner API reference.

## Remaining runtime work

The renderer is a hand-anchored 2.5D procedural field, not a physically simulated 3D combustion solver. It still needs validation in the target TouchDesigner build for shader compilation, OSC channel mapping, alpha compositing, frame time and visual balance. Persistent multi-frame trails and true 3D volumetric simulation are separate future work.
