# TouchDesigner bootstrap for Avatar 3D Fire Engine.
# Run this entire file in TouchDesigner's Textport (Alt/Option+T) or Execute DAT.
# Tested API target: TouchDesigner 2023.1+; uses built-in OSC In CHOP and Script TOP.

def build_avatar_fire_engine():
    import textwrap
    root = op("/project1")
    if root is None:
        raise RuntimeError("Create or open a TouchDesigner project with /project1.")

    old = root.op("avatar_fire_engine")
    if old is not None:
        old.destroy()

    comp = root.create("baseCOMP", "avatar_fire_engine")
    comp.nodeX = 0
    comp.nodeY = 0

    osc = comp.create("oscinCHOP", "oscin1")
    osc.par.port = 7001
    osc.nodeX = 0
    osc.nodeY = 0

    script = comp.create("scriptTOP", "fire_render")
    script.nodeX = 300
    script.nodeY = 0

    callbacks = comp.create("textDAT", "fire_callbacks")
    callbacks.text = textwrap.dedent(r'''
        import numpy as np
        import time

        def _read(chop, name, default=0.0):
            if chop is None:
                return default
            candidates = (
                "avatar_fire_" + name,
                "avatar_fire_fire_" + name,
                name
            )
            for candidate in candidates:
                channel = chop.chan(candidate)
                if channel is not None and len(channel):
                    return float(channel[0])
            # OSC In CHOP channel naming can differ slightly by TD build.
            suffix = "_" + name
            for channel in chop.chans():
                if channel.name.endswith(suffix) and len(channel):
                    return float(channel[0])
            return default

        def onCook(scriptOp):
            width, height = 512, 512
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            xx /= max(1, width - 1)
            yy /= max(1, height - 1)

            osc = op('/project1/avatar_fire_engine/oscin1')
            active = _read(osc, 'active', 0.0)
            intensity = np.clip(_read(osc, 'intensity', 0.0), 0.0, 1.0)
            hand_x = np.clip(_read(osc, 'x', 0.5), 0.0, 1.0)
            hand_y = np.clip(_read(osc, 'y', 0.5), 0.0, 1.0)
            vx = _read(osc, 'vx', 0.0)
            vy = _read(osc, 'vy', 0.0)
            charge = np.clip(_read(osc, 'charge', 0.0), 0.0, 1.0)
            cast = np.clip(_read(osc, 'cast', 0.0), 0.0, 1.0)

            t = time.time()
            # Convert mirrored camera coordinates into TOP coordinates.
            cx = 0.10 + hand_x * 0.80
            base_y = 0.12 + hand_y * 0.68
            height_gain = 0.34 + intensity * 0.40 + charge * 0.14 + cast * 0.18
            height_gain = np.clip(height_gain, 0.25, 0.92)
            rise = (base_y - yy) / height_gain
            sway = (np.sin(yy * 19.0 - t * 5.0) * 0.025 +
                    np.sin(yy * 37.0 + t * 3.1) * 0.012)
            sway += np.clip(vx, -3.0, 3.0) * 0.012
            centerline = cx + sway * (0.3 + rise)
            width_profile = (0.025 + 0.105 * np.clip(1.0 - rise, 0.0, 1.0))
            turbulence = (np.sin(xx * 39.0 + yy * 23.0 - t * 7.0) * 0.014 +
                          np.sin(xx * 83.0 - yy * 41.0 + t * 4.0) * 0.008)
            distance = np.abs(xx - centerline + turbulence)
            body = np.clip(1.0 - distance / (width_profile + 1e-4), 0.0, 1.0)
            top_fade = np.clip((1.0 - rise) * 4.5, 0.0, 1.0)
            base_fade = np.clip(rise * 7.0 + 0.15, 0.0, 1.0)
            flame = body * top_fade * base_fade
            flame *= np.clip(active * (0.30 + intensity * 0.95), 0.0, 1.0)

            # Layered hot core, orange body and soft outer glow.
            core = np.clip(flame * 1.55, 0.0, 1.0) ** 1.7
            mid = np.clip(flame * 0.95, 0.0, 1.0) ** 1.15
            outer = np.clip(flame * 0.66, 0.0, 1.0)
            red = np.clip(outer * 1.0, 0.0, 1.0)
            green = np.clip(mid * 0.62 + core * 0.34, 0.0, 1.0)
            blue = np.clip(core * 0.22, 0.0, 1.0)
            alpha = np.clip(outer * 0.82, 0.0, 1.0)

            # Add small rising embers around the flame plume.
            ember_phase = xx * 71.0 + yy * 119.0 + t * 2.8
            embers = np.clip((np.sin(ember_phase) * np.sin(ember_phase * 0.63) - 0.965) * 24.0, 0.0, 1.0)
            ember_mask = embers * np.clip((base_y - yy) * 1.8, 0.0, 1.0) * active
            red = np.clip(red + ember_mask * 0.95, 0.0, 1.0)
            green = np.clip(green + ember_mask * 0.32, 0.0, 1.0)
            alpha = np.clip(alpha + ember_mask * 0.65, 0.0, 1.0)

            rgba = np.stack((red, green, blue, alpha), axis=-1).astype(np.float32)
            scriptOp.copyNumpyArray(rgba)
            return
    ''')
    script.par.callbacks = callbacks

    out = comp.create("nullTOP", "fire_out")
    out.inputConnectors[0].connect(script.outputConnectors[0])
    out.nodeX = 600
    out.nodeY = 0
    out.viewer = True

    comp.viewer = True
    print("Avatar 3D Fire Engine created.")
    print("OSC input: 127.0.0.1:7001 | Output TOP: /project1/avatar_fire_engine/fire_out")
    print("If the OSC channels are not detected, inspect /project1/avatar_fire_engine/oscin1 and verify channel names.")
    return comp

build_avatar_fire_engine()
