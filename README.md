# Avatar 3D

Webcam elemental effects that follow your hands.

    pip install -r requirements.txt
    python avatar_3d.py

Controls: 1 Fire · 2 Water · 3 Earth · 4 Air · Space cast · R reset · D debug · Q/Esc quit. The on-screen selector also switches elements and cycles Low/Medium/High quality. Pinch to charge and release to cast; open palm expands effects; fist compresses them.

## Effect modules

- `air_effect.py` — spiral air crescents and motes.
- `water_effect.py` — water ribbon, orbiting gather, launch, and droplets.
- `fire_effect.py` — flame tongues, embers, and smoke.
- `earth_effect.py` — inertial rocks and group launch.
- `effect_common.py` — shared filtering, procedural geometry, and ribbon mesh.
- `element_particles.py` — generated soft sprites using Panda3D's CPU particle API.
- `hand_interaction.py` — pinch, fist, open-palm and release-cast state.
- `elemental_ui.py` — mouse element selector, charge/status HUD and debug overlay.
- `performance_manager.py` — FPS estimate and Low/Medium/High particle density.
- `avatar_3d.py` — webcam/tracking app and per-hand effect dispatcher.

## Particle reference

Soft CPU particle layers use Panda3D's built-in `ParticleEffect` API, with the
configuration approach informed by the MIT-licensed
[panda3d-particles project](https://github.com/hpoggie/panda3d-particles).
No upstream source files or textures are copied; particle textures are
generated at runtime. The GPU particle alternative
[p3d_gpu_particle](https://github.com/wezu/p3d_gpu_particle) uses GLSL 1.40 /
OpenGL 3.1, so it is not used with this Mac's OpenGL 2.1 context.

## Browser demo

Try the browser-based elemental interaction demo:

**[Launch Avatar 3D Live Demo](https://ouahiba99.github.io/avatar-3d/)**

The browser demo uses MediaPipe Tasks Vision and the webcam to track hands locally, with selectable Air, Water, Fire, and Earth visual effects. Camera access requires HTTPS and user permission.

> The live page is a lightweight browser companion inspired by the Python/Panda3D renderer. It is not the desktop Panda3D application running in the browser; the original local application and its full procedural 3D effects remain available through the Python setup below.

GitHub Actions deploys the root index.html to GitHub Pages when it changes on main.
