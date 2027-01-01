"""Small quality/FPS controller for optional CPU particle density."""

import math


QUALITY_FACTORS = {"LOW": 0.55, "MEDIUM": 1.0, "HIGH": 1.35}


class PerformanceManager:
    def __init__(self, quality="MEDIUM"):
        self.quality = quality if quality in QUALITY_FACTORS else "MEDIUM"
        self.fps = 0.0
        self._fps_tau = 0.6
        self._slow_time = 0.0
        self.quality_changed = False

    def update(self, dt):
        self.quality_changed = False
        if dt <= 0:
            return self.fps
        instantaneous = 1.0 / dt
        alpha = 1.0 - math.exp(-dt / self._fps_tau)
        self.fps += (instantaneous - self.fps) * alpha
        if self.fps < 28.0:
            self._slow_time += dt
            if self._slow_time >= 0.9 and self.quality != "LOW":
                self.quality = "MEDIUM" if self.quality == "HIGH" else "LOW"
                self._slow_time = 0.0
                self.quality_changed = True
        else:
            self._slow_time = 0.0
        return self.fps

    @property
    def particle_factor(self):
        return QUALITY_FACTORS[self.quality]

    def set_quality(self, quality):
        if quality not in QUALITY_FACTORS:
            raise ValueError(f"Unknown quality preset: {quality}")
        self.quality = quality
        self._slow_time = 0.0
        return self.particle_factor

    @staticmethod
    def count_particle_capacity(effects):
        total = 0
        for effect in effects.values():
            for renderer in effect.renderers.values():
                for name in ("dust", "droplets", "bubbles", "embers", "smoke"):
                    layer = getattr(renderer, name, None)
                    if layer is not None:
                        total += layer.pool_size
        return total
