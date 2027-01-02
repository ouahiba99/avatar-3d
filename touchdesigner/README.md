# Avatar 3D → TouchDesigner Cinematic Fire

Optional desktop VFX output for the browser-based MediaPipe tracker. TouchDesigner does not open a second webcam: the browser retains camera ownership and sends only hand-motion metadata over loopback.

## Signal path

`Browser MediaPipe → browser_bridge.js → WebSocket 127.0.0.1:8765 → OSC/UDP 127.0.0.1:7001 → OSC In CHOP → Script TOP → fire_out`

The WebSocket and OSC addresses are unchanged from the original working bridge.

## Cinematic renderer

The bootstrap creates `/project1/avatar_fire_engine`:

| Operator | Purpose |
| --- | --- |
| `oscin1` | Receives `/avatar/fire/*` on UDP 7001 |
| `fire_render` | 512×512 transparent RGBA procedural renderer |
| `fire_callbacks` | Cached NumPy renderer and particle state |
| `fire_out` | Stable output TOP for downstream compositing |

The renderer combines:
- Seven independently animated, tapered flame tongues with multi-frequency domain warping and hand-following flow.
- Palm ignition; pinch/charge compresses the flame into a bright fire orb.
- Fire punch: a cast or fast fist drive launches a tapered flame burst along smoothed hand velocity.
- Fire shield: an open palm creates a segmented, rotating circular flame guard with animated arc breakup.
- A temperature-ramped inner core, broad glow, drifting smoke wisps and persistent ember particles.
- Smoothed hand position, velocity and energy response to reduce tracking jitter.
- Stateful cast envelope with fast attack and controlled decay for anticipation, impact and follow-through.
- Integrated gesture phase and circular-motion energy that drives a continuous spiral ribbon around the hand.

Gesture modes use the existing OSC values: pinch, fist, open_palm, speed, charge, cast, vx and vy. The bridge protocol and ports do not change.

The output remains transparent RGBA. Composite `fire_out` over the camera or another scene using a TouchDesigner Composite TOP / Container COMP.

## 1. Start the local bridge (macOS)

From the repository root:

```bash
python3 -m venv .venv-td
source .venv-td/bin/activate
python -m pip install -r touchdesigner/bridge/requirements.txt
python touchdesigner/bridge/server.py
```

Keep the bridge terminal running. It listens on `127.0.0.1:8765` and sends OSC to `127.0.0.1:7001`.

If you already have a bridge process listening on port 8765, reuse it; do not start a second instance.

## 2. Build / rebuild the TouchDesigner network

1. Open TouchDesigner on the same Mac.
2. Open the Textport with Option/Alt + T.
3. Execute the full contents of `touchdesigner/project/build_fire_engine.py`.
4. The bootstrap replaces `/project1/avatar_fire_engine`. This resets that component, so save a copy of any custom edits inside it first.
5. View `/project1/avatar_fire_engine/fire_out` or connect it to your compositor.

The OSC In CHOP listens on UDP 7001. The callback supports common TouchDesigner OSC channel-name sanitizations. If the output is transparent, inspect `oscin1` and verify that the `active`, `intensity`, `x`, `y`, `charge`, and `cast` channels are changing.

## 3. Connect the browser

1. Open the Avatar 3D web app on the same Mac.
2. Enable the webcam and select **Fire**.
3. Click **Connect TouchDesigner**.
4. Move your hand to steer the flowing flame, pinch and hold to form a bright fire orb, open your palm to raise a rotating shield, then move your hand in a deliberate circle to build a spiral ribbon, and drive a fast fist/cast gesture to launch a directional fire punch with a short follow-through.

The browser VFX continue to work when TouchDesigner is disconnected.

## Performance and tuning

- The current renderer is a 512×512 NumPy Script TOP. If cooking is too expensive, change `width, height = 512, 512` in `fire_callbacks` to `384, 384` or `256, 256`.
- Check the Script TOP Info CHOP's `cook_time` and `errors` channels while moving.
- For a higher-end production pass, the next optimization is to port the pixel-field generation to a GLSL TOP and keep particle simulation on the GPU. The Script TOP is retained here for broad compatibility and straightforward tuning.
- If smoke is too strong over bright footage, reduce `smoke_alpha`; for less glow, reduce `glow`.
- The renderer uses only built-in NumPy and TouchDesigner APIs; it does not require pip packages inside TouchDesigner.

## Troubleshooting

- **Port 8765 already in use:** identify the listener with `lsof -nP -iTCP:8765 -sTCP:LISTEN`. If it is `touchdesigner/bridge/server.py`, leave it running and reuse it.
- **No OSC channels:** run `lsof -nP -iUDP:7001` and confirm TouchDesigner owns the port.
- **No flame:** inspect `oscin1`; confirm `active` becomes 1 and `intensity` rises above zero.
- **TOP errors:** inspect the `fire_callbacks` DAT and Script TOP error flag. Confirm `fire_out` is connected to `fire_render`.
- **Camera privacy:** webcam frames remain in the browser. Only hand tracking values are sent to the local bridge.

## Scope

This TouchDesigner network currently implements Fire. Water, Air and Earth remain in the browser renderer / Panda3D desktop renderer and can be added to TouchDesigner as separate networks later.
