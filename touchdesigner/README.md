# Avatar 3D → TouchDesigner Cinematic GPU Fire

Optional desktop VFX output for the browser-based hand tracker. TouchDesigner does not open a second webcam: the browser retains camera ownership and sends only hand-motion metadata over loopback.

## Signal path

`Browser MediaPipe → browser_bridge.js → WebSocket 127.0.0.1:8765 → OSC/UDP 127.0.0.1:7001 → OSC In CHOP → GLSL TOP → fire_out`

The existing WebSocket and OSC addresses are unchanged.

## GPU renderer

Use the new bootstrap `touchdesigner/project/build_fire_engine_gpu.py`. It creates `/project1/avatar_fire_engine`:

| Operator | Purpose |
| --- | --- |
| `oscin1` | Receives `/avatar/fire/*` on UDP 7001 |
| `fire_shader` | Embedded GLSL pixel shader |
| `fire_render` | 512×512 GPU-rendered transparent RGBA field |
| `fire_out` | Stable output TOP for downstream compositing |

The shader generates five turbulent flame tongues, a temperature-ramped hot core, smoke, animated embers, and gesture forms:
- **Pinch / charge:** compact palm orb and corona.
- **Open palm:** segmented rotating fire shield.
- **Fast cast:** directional fire lance and impact flare.
- **Circular hand motion:** coherent spiral ribbon.
- **Hand movement:** smooth-looking velocity-oriented plume lean.

The per-pixel field is rendered by GLSL on the GPU. Python only builds the network and binds existing OSC channels to uniforms; it does not generate a NumPy image every frame.

## 1. Start the local bridge (macOS)

From the repository root:

```bash
python3 -m venv .venv-td
source .venv-td/bin/activate
python -m pip install -r touchdesigner/bridge/requirements.txt
python touchdesigner/bridge/server.py
```

If a bridge process already listens on port 8765, reuse it; do not start a second instance. TouchDesigner listens for OSC on UDP 7001.

## 2. Build the GPU network

1. Open TouchDesigner on the same Mac as the browser.
2. Open the Textport with Option/Alt + T.
3. Execute the full contents of `touchdesigner/project/build_fire_engine_gpu.py`.
4. This replaces `/project1/avatar_fire_engine`; save custom edits before rebuilding.
5. View `/project1/avatar_fire_engine/fire_out` or connect it to your compositor.

The GLSL TOP is configured at 512×512. It reads `uTime`, `uHand`, `uGesture`, and `uMotion` uniforms from the OSC In CHOP's literal slash-delimited channel names (for example, `avatar/fire/active`, `avatar/fire/x`, and `avatar/fire/open_palm`). The builder includes safe defaults until each channel arrives. The shader outputs premultiplied RGBA so fully transparent pixels have zero RGB and do not leave a red fringe when composited. Composite `fire_out` over the camera or another scene using a premultiplied-alpha compatible composite mode.

## 3. Use the gestures

1. Open Avatar 3D on the same Mac.
2. Enable the webcam, select **Fire**, and click **Connect TouchDesigner**.
3. Move your hand to steer the plume, pinch and hold to charge an orb, open your palm for a shield, circle your hand to build a spiral, and make a fast cast to launch a fire lance.

This pass intentionally retains the existing single-hand tracking protocol (hands and arms only). It does not add full-body pose tracking or second-hand choreography. Browser VFX continue to work if TouchDesigner is disconnected.

## Validation

Run:

```bash
python touchdesigner/project/validate_fire_engine.py
```

CI validates the Python bootstrap, embedded shader contracts, uniforms, and gesture feature presence. It cannot compile the shader against the target TouchDesigner/Vulkan runtime or certify its visual quality. After rebuilding, inspect the GLSL TOP's Info DAT / warnings for compile diagnostics and monitor its cook time while moving. The shader uses `TDOutputSwizzle` for TouchDesigner's output format.

## Privacy and scope

Webcam frames remain in the browser. Only hand tracking metadata is sent to the local bridge. This TouchDesigner network currently implements Fire; Water, Air and Earth remain in the browser/Panda3D renderers.


## Graphics references

See [Fire VFX engineering notes](FIRE_VFX_ENGINEERING_NOTES.md) for the shader techniques, official TouchDesigner documentation, and runtime limitations used to guide this renderer.
