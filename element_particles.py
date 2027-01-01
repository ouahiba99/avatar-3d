"""Small generated-texture particle layers using Panda3D's CPU particle API.

The configuration pattern is informed by the MIT-licensed
https://github.com/hpoggie/panda3d-particles project. No third-party source or
textures are vendored; the sprite texture is generated procedurally here.
"""

import numpy as np
from panda3d.core import Texture, Vec3, Vec4
from panda3d.physics import BaseParticleEmitter, BaseParticleRenderer
from direct.particles.ParticleEffect import ParticleEffect
from direct.particles.Particles import Particles

_SOFT_TEXTURE = None


def _soft_particle_texture():
    global _SOFT_TEXTURE
    if _SOFT_TEXTURE is not None:
        return _SOFT_TEXTURE
    y, x = np.mgrid[-1.0:1.0:32j, -1.0:1.0:32j]
    radius = np.sqrt(x * x + y * y)
    alpha = np.clip(1.0 - radius, 0.0, 1.0) ** 1.7
    pixels = np.full((32, 32, 4), 255, dtype=np.uint8)
    pixels[:, :, 3] = (alpha * 255).astype(np.uint8)
    _SOFT_TEXTURE = Texture("generated-soft-particle")
    _SOFT_TEXTURE.setup2dTexture(
        32, 32, Texture.T_unsigned_byte, Texture.F_rgba)
    _SOFT_TEXTURE.setRamImage(pixels.tobytes())
    _SOFT_TEXTURE.setMinfilter(Texture.FT_linear)
    _SOFT_TEXTURE.setMagfilter(Texture.FT_linear)
    _SOFT_TEXTURE.setWrapU(Texture.WM_clamp)
    _SOFT_TEXTURE.setWrapV(Texture.WM_clamp)
    return _SOFT_TEXTURE


class ElementParticleLayer:
    """Reusable CPU particle layer with a generated soft sprite."""

    def __init__(self, parent, name, color, pool=36, birth_rate=0.075,
                 lifetime=0.8, size=0.14, launch=(0.0, 0.0, 1.0),
                 amplitude=0.35, amplitude_spread=0.3):
        self.effect = ParticleEffect(name)
        self.particles = Particles(name + "-pool", pool)
        self.base_pool_size = pool
        self.pool_size = pool
        self.base_birth_rate = birth_rate
        self.quality_factor = 1.0
        self.particles.setFactory("PointParticleFactory")
        self.particles.setRenderer("SpriteParticleRenderer")
        self.particles.setEmitter("PointEmitter")
        self.particles.setPoolSize(pool)
        self.particles.setBirthRate(birth_rate)
        self.particles.setLitterSize(1)
        self.particles.setLitterSpread(1)
        self.particles.setLocalVelocityFlag(True)
        self.particles.setSystemGrowsOlderFlag(True)

        factory = self.particles.factory
        factory.setLifespanBase(lifetime)
        factory.setLifespanSpread(lifetime * 0.22)
        factory.setMassBase(1.0)
        factory.setMassSpread(0.0)

        emitter = self.particles.emitter
        emitter.setEmissionType(BaseParticleEmitter.ETRADIATE)
        emitter.setAmplitude(amplitude)
        emitter.setAmplitudeSpread(amplitude_spread)
        emitter.setExplicitLaunchVector(Vec3(*launch))

        renderer = self.particles.renderer
        renderer.addTexture(_soft_particle_texture())
        renderer.setAlphaMode(BaseParticleRenderer.PRALPHAINOUT)
        renderer.setAlphaBlendMethod(BaseParticleRenderer.PPBLENDLINEAR)
        renderer.setColor(Vec4(*color))
        renderer.setXScaleFlag(True)
        renderer.setYScaleFlag(True)
        renderer.setInitialXScale(size * 0.45)
        renderer.setInitialYScale(size * 0.45)
        renderer.setFinalXScale(size)
        renderer.setFinalYScale(size)

        self.effect.addParticles(self.particles)
        render_parent = parent.getParent()
        if render_parent.isEmpty():
            render_parent = parent
        self.effect.start(parent=parent, renderParent=render_parent)
        self.active = True
        self.set_active(False)

    def set_active(self, active):
        if active == self.active:
            return
        self.active = active
        if active:
            self.effect.softStart()
        else:
            self.effect.softStop()

    def set_position(self, position):
        self.effect.setPos(float(position[0]), 0.0, float(position[1]))

    def set_velocity(self, velocity, vertical_fallback=0.0):
        vx, vz = float(velocity[0]), float(velocity[1])
        if abs(vx) + abs(vz) < 1e-4:
            vx, vz = 0.0, vertical_fallback
        self.particles.emitter.setExplicitLaunchVector(Vec3(vx, 0.0, vz))

    def set_quality(self, factor):
        self.quality_factor = min(max(float(factor), 0.4), 1.5)
        self.pool_size = max(8, int(round(
            self.base_pool_size * self.quality_factor)))
        self.particles.setPoolSize(self.pool_size)
        self.particles.setBirthRate(
            self.base_birth_rate / self.quality_factor)

    def destroy(self):
        self.effect.cleanup()
