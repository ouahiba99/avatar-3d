# Avatar 3D → TouchDesigner Fire Prototype

This is an optional desktop VFX output for the existing browser-based MediaPipe tracker. It does **not** replace the Three.js renderer and it does not open a second webcam.

## Data path

`Browser MediaPipe → browser_bridge.js → local WebSocket bridge → OSC/UDP → TouchDesigner OSC In CHOP → Script TOP fire renderer`

- WebSocket listens only on `127.0.0.1:8765`.
- OSC is sent only to `127.0.0.1:7001`.
- The browser sends normalized hand position, world position, velocity, pinch/fist/open-palm state, charge, cast impulse and computed fire intensity.
- The TouchDesigner Script TOP creates a procedural flame plume and embers that follow the hand anchor.
- The existing browser VFX continue to render normally if TouchDesigner is disconnected.

## 1. Install the local bridge (macOS)

From the repository root:

```bash
python3 -m venv .venv-td
source .venv-td/bin/activate
python -m pip install -r touchdesigner/bridge/requirements.txt
python touchdesigner/bridge/server.py
```

Keep this terminal running. It should report WebSocket port `8765` and OSC target `7001`.

## 2. Build the TouchDesigner network

1. Install and launch a TouchDesigner build compatible with your macOS / Apple Silicon system.
2. Open a new project.
3. Open the Textport (Option/Alt + T).
4. Open `touchdesigner/project/build_fire_engine.py`, copy its full contents into the Textport, and execute it.
5. The script creates `/project1/avatar_fire_engine` with an OSC In CHOP and a procedural Script TOP.
6. View `/project1/avatar_fire_engine/fire_out` in a TOP viewer or drag it into a Container COMP for a larger output.

The OSC In CHOP listens on UDP port 7001. If the fire TOP remains transparent, inspect the OSC In CHOP viewer and confirm that `/avatar/fire/*` channels are arriving. TouchDesigner builds can sanitize OSC channel names differently; the callback tries the common `avatar_fire_<name>` form and suffix matching.

## 3. Connect the browser

1. Start the local bridge from step 1.
2. Open the Avatar 3D web app on the same Mac.
3. Click **Enable camera** and allow webcam access.
4. Select **Fire**.
5. Click **Connect TouchDesigner** in the new integration panel.
6. Move your hand: the procedural fire plume should follow the mirrored hand position. Pinch to charge; release to send a brighter cast impulse.

The bridge is optional. If it is not running, the browser application remains usable as before.

## Troubleshooting

- **Browser says connection failed:** ensure `server.py` is still running and the browser is on the same Mac. Use the default `ws://127.0.0.1:8765` endpoint.
- **No OSC channels:** verify TouchDesigner OSC In CHOP port is 7001 and that another process is not using it.
- **TOP is transparent:** inspect the OSC channel names and the Script TOP callback DAT. Set `active` to 1 and `intensity` to 0.8 temporarily to test the renderer.
- **Performance:** the prototype uses a 512×512 NumPy Script TOP. Reduce `width, height` in `fire_callbacks` to 384 or 256 if cooking is expensive.
- **Camera privacy:** the webcam stays in the browser. Only hand-motion values are sent over loopback; no video frames are sent to TouchDesigner or the bridge.

## Scope

This first prototype intentionally implements **Fire only**. Water, Air and Earth can be added as separate TouchDesigner TOP/POP networks after validating the local data path and latency on the target machine.
