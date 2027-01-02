# Avatar 3D — cinematic elemental fire engine for TouchDesigner.
#
# Run this entire file in TouchDesigner's Textport (Option/Alt+T) or an
# Execute DAT. It rebuilds /project1/avatar_fire_engine.
#
# Input: OSC /avatar/fire/* on UDP 7001
# Output: /project1/avatar_fire_engine/fire_out (transparent RGBA TOP)
#
# Renderer: cached NumPy fields + layered turbulent flame tongues, hot core,
# smoke wisps and persistent ember particles. The OSC protocol is unchanged.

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
    comp.comment = "Avatar 3D | Cinematic elemental fire | OSC 7001"

    osc = comp.create("oscinCHOP", "oscin1")
    osc.par.port = 7001
    osc.nodeX = 0
    osc.nodeY = 0

    script = comp.create("scriptTOP", "fire_render")
    script.nodeX = 320
    script.nodeY = 0

    callbacks = comp.create("textDAT", "fire_callbacks")
    callbacks.text = textwrap.dedent(r'''
        import numpy as np
        import time
        import math

        # Persistent state survives Script TOP cooks. The pixel grid and ember
        # particles are allocated once instead of rebuilding them every frame.
        _CACHE = {}
        _STATE = {
            "last_time": None,
            "intensity": 0.0,
            "x": 0.5,
            "y": 0.58,
            "vx": 0.0,
            "vy": 0.0,
            "embers": None,
            "cast_envelope": 0.0,
            "orbit_energy": 0.0,
            "previous_angle": None,
            "previous_x": 0.5,
            "previous_y": 0.58,
            "gesture_phase": 0.0
        }

        def _read(chop, name, default=0.0):
            if chop is None:
                return default
            candidates = (
                "avatar_fire_" + name,
                "avatar_fire_fire_" + name,
                name
            )
            try:
                for candidate in candidates:
                    channel = chop.chan(candidate)
                    if channel is not None and len(channel):
                        value = float(channel[0])
                        return value if math.isfinite(value) else default
                suffix = "_" + name
                for channel in chop.chans():
                    if channel.name.endswith(suffix) and len(channel):
                        value = float(channel[0])
                        return value if math.isfinite(value) else default
            except Exception:
                pass
            return default

        def _prepare(width, height):
            if _CACHE.get("size") == (width, height):
                return
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            xx /= float(max(1, width - 1))
            yy /= float(max(1, height - 1))
            _CACHE["size"] = (width, height)
            _CACHE["xx"] = xx
            _CACHE["yy"] = yy
            _CACHE["rng"] = np.random.default_rng(7319)
            _STATE["embers"] = None

        def _init_embers():
            if _STATE["embers"] is not None:
                return
            rng = _CACHE["rng"]
            count = 54
            _STATE["embers"] = {
                "x": rng.uniform(0.0, 1.0, count).astype(np.float32),
                "y": rng.uniform(0.0, 1.0, count).astype(np.float32),
                "vx": rng.normal(0.0, 0.045, count).astype(np.float32),
                "vy": rng.uniform(0.12, 0.38, count).astype(np.float32),
                "life": rng.uniform(0.0, 1.0, count).astype(np.float32),
                "size": rng.uniform(1.0, 2.8, count).astype(np.float32)
            }

        def _draw_embers(rgb, alpha, cx, base_y, dt, strength, width, height):
            if strength < 0.025:
                return
            _init_embers()
            p = _STATE["embers"]
            rng = _CACHE["rng"]
            p["life"] -= dt * (0.20 + strength * 0.25)
            p["x"] += p["vx"] * dt * (0.65 + strength)
            p["y"] -= p["vy"] * dt * (0.65 + strength * 0.9)
            dead = (p["life"] <= 0.0) | (p["y"] < 0.015) | (p["x"] < -0.03) | (p["x"] > 1.03)
            n = int(np.count_nonzero(dead))
            if n:
                p["x"][dead] = cx + rng.normal(0.0, 0.075, n)
                p["y"][dead] = base_y + rng.uniform(-0.015, 0.035, n)
                p["vx"][dead] = rng.normal(0.0, 0.065, n)
                p["vy"][dead] = rng.uniform(0.16, 0.48, n)
                p["life"][dead] = rng.uniform(0.45, 1.0, n)
                p["size"][dead] = rng.uniform(1.0, 2.8, n)

            # Small local stamps avoid a full-frame distance test per particle.
            for i in range(len(p["x"])):
                life = float(np.clip(p["life"][i], 0.0, 1.0))
                if life <= 0.0:
                    continue
                px = int(p["x"][i] * (width - 1))
                py = int(p["y"][i] * (height - 1))
                radius = int(max(2, p["size"][i] * (1.0 + life)))
                x0, x1 = max(0, px-radius), min(width, px+radius+1)
                y0, y1 = max(0, py-radius, ), min(height, py+radius+1)
                if x0 >= x1 or y0 >= y1:
                    continue
                gy, gx = np.mgrid[y0:y1, x0:x1]
                d2 = ((gx-px)**2 + (gy-py)**2) / float(max(1, radius*radius))
                stamp = np.exp(-d2 * 3.8).astype(np.float32) * life * strength
                rgb[y0:y1, x0:x1, 0] = np.maximum(rgb[y0:y1, x0:x1, 0], stamp)
                rgb[y0:y1, x0:x1, 1] = np.maximum(rgb[y0:y1, x0:x1, 1], stamp * 0.48)
                rgb[y0:y1, x0:x1, 2] = np.maximum(rgb[y0:y1, x0:x1, 2], stamp * 0.10)
                alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], stamp * 0.92)

        def onCook(scriptOp):
            width, height = 512, 512
            _prepare(width, height)
            xx, yy = _CACHE["xx"], _CACHE["yy"]

            osc = op("/project1/avatar_fire_engine/oscin1")
            active = 1.0 if _read(osc, "active", 0.0) > 0.5 else 0.0
            intensity = float(np.clip(_read(osc, "intensity", 0.0), 0.0, 1.0))
            hand_x = float(np.clip(_read(osc, "x", 0.5), 0.0, 1.0))
            hand_y = float(np.clip(_read(osc, "y", 0.5), 0.0, 1.0))
            vx = float(np.clip(_read(osc, "vx", 0.0), -3.0, 3.0))
            vy = float(np.clip(_read(osc, "vy", 0.0), -3.0, 3.0))
            charge = float(np.clip(_read(osc, "charge", 0.0), 0.0, 1.0))
            cast = float(np.clip(_read(osc, "cast", 0.0), 0.0, 1.0))
            pinch = float(np.clip(_read(osc, "pinch", 0.0), 0.0, 1.0))
            fist = float(np.clip(_read(osc, "fist", 0.0), 0.0, 1.0))
            open_palm = float(np.clip(_read(osc, "open_palm", 0.0), 0.0, 1.0))
            speed = float(np.clip(_read(osc, "speed", 0.0), 0.0, 3.0))

            now = time.time()
            previous = _STATE["last_time"]
            dt = 1.0 / 60.0 if previous is None else float(np.clip(now-previous, 1.0/120.0, 0.05))
            _STATE["last_time"] = now

            # Smooth tracking and energy to avoid visible jumps from landmark jitter.
            target = active * max(0.10, intensity)
            follow = 1.0 - math.exp(-dt * (11.0 if target > _STATE["intensity"] else 6.5))
            _STATE["intensity"] += (target - _STATE["intensity"]) * follow
            anchor_follow = 1.0 - math.exp(-dt * 15.0)
            _STATE["x"] += (hand_x - _STATE["x"]) * anchor_follow
            _STATE["y"] += (hand_y - _STATE["y"]) * anchor_follow
            velocity_follow = 1.0 - math.exp(-dt * 9.0)
            _STATE["vx"] += (vx - _STATE["vx"]) * velocity_follow
            _STATE["vy"] += (vy - _STATE["vy"]) * velocity_follow
            vx_s = _STATE["vx"]
            vy_s = _STATE["vy"]
            # Stateful gesture animation: a cast has a sharp attack and
            # controlled decay; circular travel accumulates orbital energy.
            cast_target = max(cast, fist * min(1.0, speed * 0.8)) * active
            attack = 1.0 - math.exp(-dt * 22.0)
            release = math.exp(-dt * 3.6)
            _STATE["cast_envelope"] = max(_STATE["cast_envelope"] * release, cast_target * attack)
            old_angle = _STATE["previous_angle"]
            current_angle = math.atan2(0.5 - _STATE["y"], _STATE["x"] - 0.5)
            if old_angle is not None:
                delta_angle = (current_angle - old_angle + math.pi) % (2.0 * math.pi) - math.pi
                orbit_target = min(1.0, abs(delta_angle) / max(dt, 1e-4) * 0.055)
                _STATE["orbit_energy"] += (orbit_target - _STATE["orbit_energy"]) * (1.0 - math.exp(-dt * 4.5))
            _STATE["previous_angle"] = current_angle
            _STATE["previous_x"], _STATE["previous_y"] = _STATE["x"], _STATE["y"]
            _STATE["gesture_phase"] += dt * (2.0 + speed * 2.5 + _STATE["orbit_energy"] * 3.0)
            cast_envelope = float(np.clip(_STATE["cast_envelope"], 0.0, 1.0))
            orbit_energy = float(np.clip(_STATE["orbit_energy"], 0.0, 1.0))
            power = float(np.clip(_STATE["intensity"] + cast_envelope * 0.48, 0.0, 1.0))
            cx = 0.10 + _STATE["x"] * 0.80
            base_y = float(np.clip(0.12 + _STATE["y"] * 0.68, 0.10, 0.88))

            # Fire grows taller and wider as the hand charges. A cast adds a
            # short directional flare without changing the OSC interface.
            height_gain = 0.34 + power * 0.42 + charge * 0.16 + cast * 0.20
            height_gain = float(np.clip(height_gain, 0.28, 1.02))
            u = (base_y - yy) / height_gain
            t = now
            velocity_push = np.clip(vx * 0.020, -0.065, 0.065)
            cast_push = np.clip(vx * 0.045, -0.12, 0.12) * cast
            lean = velocity_push + cast_push

            # Multi-frequency domain warping breaks the smooth ribbon silhouette.
            warp = (
                np.sin(yy * 18.0 - t * 3.7 + xx * 5.0) * 0.012 +
                np.sin(yy * 37.0 + t * 2.4 - xx * 11.0) * 0.008 +
                np.sin(yy * 73.0 - t * 5.1 + xx * 19.0) * 0.0035
            )
            warp += np.sin(xx * 24.0 + yy * 17.0 - t * 2.2) * 0.009
            # Curling flow is phase-integrated, not independent noisy flicker.
            curl_phase = _STATE["gesture_phase"]
            warp += np.sin((xx-cx) * 31.0 + np.sin(yy*13.0-curl_phase)*2.4 - t*3.1) * (0.004 + orbit_energy*0.012)
            warp += np.sin((yy-base_y) * 22.0 - np.arctan2(yy-base_y, xx-cx)*3.0 + curl_phase) * orbit_energy * 0.006
            flow = np.clip(1.0 - u, 0.0, 1.0)
            center = cx + lean * (0.35 + u) + warp * (0.4 + flow)

            # Several independent flame tongues with staggered phase, taper,
            # width and height. Their overlap creates a braided elemental plume.
            tongues = (
                (-0.125, 0.72, 0.82, 0.81),
                (-0.082, 0.91, 0.94, 1.13),
                (-0.038, 0.78, 1.00, 0.94),
                ( 0.000, 1.18, 1.00, 1.28),
                ( 0.046, 0.82, 0.91, 1.02),
                ( 0.091, 0.94, 0.86, 1.16),
                ( 0.132, 0.66, 0.74, 0.88)
            )
            field = np.zeros((height, width), dtype=np.float32)
            for index, (offset, scale, height_scale, phase) in enumerate(tongues):
                tongue_u = u / height_scale
                tongue_center = center + offset * (0.28 + tongue_u * 0.92)
                tongue_center += np.sin(yy * (22.0 + index * 2.7) - t * (4.2 + phase) + index) * (0.006 + power * 0.004)
                tongue_center += np.sin(yy * 51.0 + t * (2.1 + phase) + index * 1.7) * 0.0035
                width_profile = (0.017 + 0.055 * np.clip(1.0 - tongue_u, 0.0, 1.0)) * scale
                width_profile *= (0.78 + 0.22 * np.sin(tongue_u * 9.0 - t * 2.8 + index * 1.3))
                distance = (xx - tongue_center) / np.maximum(width_profile, 0.008)
                cross_section = np.exp(-(distance * distance) * (1.15 + 0.12 * index))
                base_gate = np.clip(tongue_u * 8.0, 0.0, 1.0)
                tip_gate = np.clip((1.0 - tongue_u) * (4.4 + 0.35 * index), 0.0, 1.0)
                tongue = cross_section * base_gate * tip_gate
                tongue *= np.clip(0.72 + 0.28 * np.sin(tongue_u * 17.0 - t * 4.0 + index * 2.1), 0.0, 1.0)
                field = np.maximum(field, tongue * (0.82 if index == 3 else 0.68))

            # A turbulent central body fills the spaces between tongues.
            body_width = 0.085 + power * 0.055 + charge * 0.025
            body_center = center + np.sin(yy * 15.0 - t * 4.0) * 0.012
            body = np.exp(-(((xx - body_center) / body_width) ** 2) * 1.65)
            body *= np.clip(u * 9.0, 0.0, 1.0) * np.clip((1.0-u) * 3.2, 0.0, 1.0)
            body *= 0.42 + power * 0.25
            field = np.maximum(field, body)

            # Thin, hotter internal filaments add a white-yellow moving core.
            core_center = center + np.sin(yy * 29.0 - t * 5.7) * 0.010
            core_width = 0.018 + power * 0.012
            core = np.exp(-(((xx-core_center) / core_width) ** 2) * 2.0)
            core *= np.clip(u * 11.0, 0.0, 1.0) * np.clip((1.0-u) * 3.8, 0.0, 1.0)
            core *= 0.55 + power * 0.42

            # Broad low-opacity halo gives the fire volume without a hard edge.
            halo_width = body_width * 2.25
            halo = np.exp(-(((xx-body_center) / halo_width) ** 2) * 1.35)
            halo *= np.clip(u * 6.0, 0.0, 1.0) * np.clip((1.0-u) * 2.8, 0.0, 1.0)
            halo *= (0.10 + power * 0.12)

            # Gesture-specific bending forms, aspect-corrected for circular shields.
            aspect = float(width) / float(max(1, height))
            dx = (xx - cx) * aspect
            dy = yy - base_y
            radius = np.sqrt(dx * dx + dy * dy + 1e-8)
            angle = np.arctan2(dy, dx)
            pulse = 0.5 + 0.5 * np.sin(t * 3.4)

            # Open palm: segmented, rotating fire shield.
            shield_radius = 0.205 + 0.012 * np.sin(t * 2.6)
            ring_warp = 0.009 * np.sin(angle * 5.0 - t * 4.2) + 0.004 * np.sin(angle * 11.0 + t * 2.7)
            ring_distance = radius - shield_radius - ring_warp
            ring_arc = np.clip(0.54 + 0.46 * np.sin(angle * 4.0 - t * 3.8 + np.sin(angle * 7.0)), 0.0, 1.0)
            shield = np.exp(-((ring_distance / 0.018) ** 2) * 1.7) * ring_arc
            shield *= open_palm * active * (0.62 + power * 0.38)

            # Pinch/charge: compress the flame into a bright palm-sized orb.
            orb_radius = 0.045 + charge * 0.035
            orb = np.exp(-((radius / max(0.025, orb_radius)) ** 2) * 2.8)
            orb *= max(pinch, charge * 0.88) * active * (0.72 + pulse * 0.28)

            # Fast cast / fist drive: launch a tapered flame punch along velocity.
            direction_x = vx_s
            direction_y = -vy_s
            direction_length = math.sqrt(direction_x * direction_x + direction_y * direction_y)
            if direction_length < 0.08:
                direction_x, direction_y, direction_length = 0.0, -1.0, 1.0
            direction_x /= direction_length
            direction_y /= direction_length
            along = dx * direction_x + dy * direction_y
            across = -dx * direction_y + dy * direction_x
            punch_strength = cast_envelope
            punch_width = 0.025 + np.clip(along, 0.0, 0.62) * 0.105
            punch_profile = np.exp(-((across / np.maximum(punch_width, 0.018)) ** 2) * 2.2)
            punch_gate = np.clip(along / 0.045, 0.0, 1.0) * np.clip((0.72 - along) / 0.20, 0.0, 1.0)
            punch = punch_profile * punch_gate * punch_strength
            punch *= np.clip(0.82 + 0.18 * np.sin(along * 45.0 - t * 10.0), 0.0, 1.0)

            # Small ignition remains visible between deliberate moves.
            ignition = np.exp(-((radius / 0.075) ** 2) * 2.0) * active * (0.16 + power * 0.18)
            # Circular bending forms a moving spiral ribbon around the palm.
            spiral_radius = radius - (0.105 + 0.025*np.sin(angle*2.0-curl_phase*1.7))
            spiral_phase = angle*2.0 - curl_phase*1.8 + np.sin(radius*24.0-t*4.0)*0.35
            spiral = np.exp(-((spiral_radius/0.026)**2)*1.7)
            spiral *= np.clip(0.55 + 0.45*np.sin(spiral_phase), 0.0, 1.0)
            spiral *= orbit_energy * active * (0.42 + power*0.58)
            gesture_field = np.maximum(np.maximum(shield, punch), np.maximum(np.maximum(orb, ignition), spiral))
            field = np.maximum(field, gesture_field * 1.15)
            core = np.maximum(core, orb * 0.95 + punch * 0.48 + shield * 0.35 + spiral * 0.42)

            heat = np.clip(field * (0.82 + power * 0.32) + core * 0.52, 0.0, 1.35)
            # Temperature-inspired ramp: red edges, orange body, yellow and
            # near-white hottest filaments.
            red = np.clip(heat * 2.6 + halo * 0.8, 0.0, 1.0)
            green = np.clip((heat - 0.16) * 1.75 + core * 0.42, 0.0, 1.0)
            blue = np.clip((heat - 0.76) * 2.9 + core * 0.12, 0.0, 1.0)
            flame_alpha = np.clip(field * 0.92 + core * 0.32 + halo * 0.42, 0.0, 1.0)

            # Smoke wisps rise from the upper flame, stay subtle, and remain
            # transparent so the TOP can be composited over the camera.
            smoke = np.zeros((height, width), dtype=np.float32)
            smoke_zone = np.clip((u - 0.48) * 1.9, 0.0, 1.0) * np.clip((1.55-u) * 1.35, 0.0, 1.0)
            for i in range(4):
                smoke_center = cx + np.sin(yy * (8.0 + i * 1.8) + t * (0.55 + i * 0.12) + i * 2.0) * (0.035 + i * 0.009)
                smoke_width = 0.025 + i * 0.008 + np.clip(u, 0.0, 1.5) * 0.018
                wisp = np.exp(-(((xx-smoke_center) / smoke_width) ** 2) * 1.8)
                smoke = np.maximum(smoke, wisp * smoke_zone * (0.10 + power * 0.10))
            smoke_alpha = np.clip(smoke * 0.36, 0.0, 0.20)

            # Compose smoke behind fire in straight-alpha RGBA.
            smoke_rgb = np.empty((height, width, 3), dtype=np.float32)
            smoke_rgb[..., 0] = 0.22
            smoke_rgb[..., 1] = 0.205
            smoke_rgb[..., 2] = 0.19
            fire_rgb = np.stack((red, green, blue), axis=-1).astype(np.float32)
            combined_alpha = flame_alpha + smoke_alpha * (1.0-flame_alpha)
            combined_rgb = fire_rgb * flame_alpha[..., None] + smoke_rgb * (smoke_alpha * (1.0-flame_alpha))[..., None]
            combined_rgb /= np.maximum(combined_alpha[..., None], 1e-5)

            # A final glow veil extends slightly beyond the flame body.
            glow = np.clip(halo * 0.50, 0.0, 0.12)
            combined_rgb[..., 0] = np.clip(combined_rgb[..., 0] + glow * 0.95, 0.0, 1.0)
            combined_rgb[..., 1] = np.clip(combined_rgb[..., 1] + glow * 0.26, 0.0, 1.0)
            combined_alpha = np.clip(combined_alpha + glow * 0.42, 0.0, 1.0)

            _draw_embers(combined_rgb, combined_alpha, cx, base_y, dt, power, width, height)
            rgba = np.empty((height, width, 4), dtype=np.float32)
            rgba[..., :3] = np.clip(combined_rgb, 0.0, 1.0)
            rgba[..., 3] = np.clip(combined_alpha, 0.0, 1.0)
            scriptOp.copyNumpyArray(rgba)
            return
    ''')
    script.par.callbacks = callbacks

    out = comp.create("nullTOP", "fire_out")
    out.inputConnectors[0].connect(script.outputConnectors[0])
    out.nodeX = 640
    out.nodeY = 0
    out.viewer = True

    comp.viewer = True
    print("Avatar 3D Cinematic Fire Engine created.")
    print("OSC input: 127.0.0.1:7001 | Output TOP: /project1/avatar_fire_engine/fire_out")
    print("Layers: flowing flame, palm ignition, charge orb, fire punch, rotating shield, smoke and embers.")
    print("The browser bridge and OSC message paths are unchanged.")
    return comp

build_avatar_fire_engine()
