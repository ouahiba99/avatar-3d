"""Compact futuristic element selector and status/debug HUD."""

from direct.gui import DirectGuiGlobals as DGG
from direct.gui.DirectGui import DirectButton, DirectFrame
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import TextNode

ELEMENTS = ("fire", "water", "earth", "air")
COLORS = {
    "fire": (1.0, 0.42, 0.12, 1.0),
    "water": (0.25, 0.85, 0.88, 1.0),
    "earth": (0.72, 0.58, 0.38, 1.0),
    "air": (0.72, 0.88, 0.96, 1.0),
}


class ElementalUI:
    def __init__(self, parent, on_select, on_quality, on_debug):
        self.on_select = on_select
        self.on_quality = on_quality
        self.on_debug = on_debug
        self.quality = "MEDIUM"
        self.debug = False
        self.last_refresh = -1.0
        self.panel = DirectFrame(
            parent=parent, frameSize=(-0.54, 0.54, -0.31, 0.31),
            frameColor=(0.015, 0.035, 0.06, 0.82), relief=DGG.FLAT,
            pos=(1.18, 0, 0.66))
        self.title = OnscreenText(
            text="ELEMENTAL CONTROL", parent=self.panel,
            pos=(-0.47, 0.235), scale=0.042, align=TextNode.ALeft,
            fg=(0.72, 0.87, 0.98, 1), shadow=(0, 0, 0, 0.6))
        self.buttons = {}
        for index, element in enumerate(ELEMENTS):
            button = DirectButton(
                parent=self.panel, text=element.upper(),
                text_scale=0.036, text_fg=COLORS[element],
                frameSize=(-0.105, 0.105, -0.045, 0.045),
                frameColor=(0.04, 0.09, 0.14, 0.9),
                relief=DGG.FLAT,
                pos=(-0.385 + index * 0.255, 0, 0.13),
                command=on_select, extraArgs=[element])
            self.buttons[element] = button

        self.status = OnscreenText(
            text="TRACKING: --", parent=self.panel,
            pos=(-0.47, 0.005), scale=0.036, align=TextNode.ALeft,
            fg=(0.82, 0.9, 0.96, 1), shadow=(0, 0, 0, 0.6), mayChange=True)
        self.charge_bg = DirectFrame(
            parent=self.panel, frameSize=(-0.46, 0.46, -0.018, 0.018),
            frameColor=(0.05, 0.12, 0.17, 1), relief=DGG.FLAT,
            pos=(0, 0, -0.065))
        self.charge_fill = DirectFrame(
            parent=self.panel, frameSize=(0.0, 0.001, -0.015, 0.015),
            frameColor=COLORS["fire"], relief=DGG.FLAT,
            pos=(-0.46, 0, -0.065))
        self.quality_button = DirectButton(
            parent=self.panel, text="QUALITY: MEDIUM",
            text_scale=0.032, text_fg=(0.68, 0.86, 0.94, 1),
            frameSize=(-0.19, 0.19, -0.038, 0.038),
            frameColor=(0.035, 0.075, 0.11, 0.9), relief=DGG.FLAT,
            pos=(-0.245, 0, -0.205), command=self._cycle_quality)
        self.debug_button = DirectButton(
            parent=self.panel, text="DEBUG: OFF",
            text_scale=0.032, text_fg=(0.68, 0.86, 0.94, 1),
            frameSize=(-0.16, 0.16, -0.038, 0.038),
            frameColor=(0.035, 0.075, 0.11, 0.9), relief=DGG.FLAT,
            pos=(0.26, 0, -0.205), command=self.toggle_debug)
        self.debug_text = OnscreenText(
            text="", parent=parent, pos=(-1.70, 0.36), scale=0.037,
            align=TextNode.ALeft, fg=(0.78, 0.95, 1.0, 1),
            shadow=(0, 0, 0, 0.8), mayChange=True)
        self.debug_text.hide()
        self.selected = None

    def _cycle_quality(self):
        order = ("LOW", "MEDIUM", "HIGH")
        self.quality = order[(order.index(self.quality) + 1) % len(order)]
        self.set_quality(self.quality)
        self.on_quality(self.quality)

    def set_quality(self, quality):
        self.quality = quality
        self.quality_button["text"] = f"QUALITY: {self.quality}"

    def toggle_debug(self):
        self.debug = not self.debug
        self.debug_button["text"] = f"DEBUG: {'ON' if self.debug else 'OFF'}"
        self.on_debug(self.debug)
        if self.debug:
            self.debug_text.show()
        else:
            self.debug_text.hide()

    def set_debug(self, enabled):
        if self.debug != enabled:
            self.toggle_debug()

    def set_element(self, element):
        self.selected = element
        for name, button in self.buttons.items():
            button["frameColor"] = (
                (0.11, 0.20, 0.27, 1.0) if name == element
                else (0.04, 0.09, 0.14, 0.9))
        self.charge_fill["frameColor"] = COLORS.get(
            element, (0.5, 0.8, 1.0, 1.0))

    def update(self, now, element, hands, fps, particle_count):
        if now - self.last_refresh < 0.08:
            return
        self.last_refresh = now
        if element != self.selected:
            self.set_element(element)
        if hands:
            hand = max(hands, key=lambda value: value.charge)
            self.status.setText(
                f"HANDS {len(hands)}  |  {hand.gesture}  |  "
                f"TRACK {hand.confidence:.0%}  |  SPEED {hand.speed:.0f}")
            charge = min(max(hand.charge, 0.0), 1.0)
            self.charge_fill["frameSize"] = (
                0.0, max(0.001, 0.92 * charge), -0.015, 0.015)
            if self.debug:
                self.debug_text.setText(
                    f"{element.upper()}  FPS {fps:.1f}  POOL {particle_count}\n"
                    f"pinch {hand.pinch_ratio:.2f}  charge {charge:.2f}\n"
                    f"velocity ({hand.vx:.2f}, {hand.vz:.2f})\n"
                    f"accel ({hand.ax:.1f}, {hand.az:.1f})  roll {hand.rotation:.2f}"
                )
        else:
            self.status.setText("TRACKING: SHOW YOUR HAND")
            self.charge_fill["frameSize"] = (0.0, 0.001, -0.015, 0.015)
            if self.debug:
                self.debug_text.setText(
                    f"{element.upper()}  FPS {fps:.1f}  POOL {particle_count}\n"
                    "No tracked hand")

    def destroy(self):
        self.panel.destroy()
        self.debug_text.destroy()
