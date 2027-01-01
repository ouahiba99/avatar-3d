import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.188.0/build/three.module.js";
import {
  imageToViewport,
  viewportToWorld,
  coverCrop,
  predictPosition,
  angleDelta,
  computeParallelTransportFramesInto,
  sampleCatmullRomInto
} from "./motion_core.mjs";

const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const damp = (a, b, lambda, dt) => THREE.MathUtils.damp(a, b, lambda, clamp(dt, 0, 0.05));
const smoothstep = (a, b, v) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

const PALETTES = {
  air: ["#d8f4ff", "#78cfff", "#ffffff", "#3e8ec9"],
  water: ["#19a8d4", "#6fe9ff", "#e8ffff", "#0d5e8c"],
  fire: ["#ff4b1f", "#ffa62e", "#fff4b8", "#9e1c14"],
  earth: ["#a98155", "#d4b07e", "#edd9b0", "#5f744f"]
};

const asColor = value => new THREE.Color(value);

// Pre-allocated scratch vectors to keep the render loop allocation-free.
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _vSide = new THREE.Vector3();
const _vUp = new THREE.Vector3(0, 1, 0);
const FRAME_UP = { x: 0, y: 0, z: 1 };
const _vCam = new THREE.Vector3(0, 0, 1);
const _vMid = new THREE.Vector3();
const _vStart = new THREE.Vector3();
const _vEnd = new THREE.Vector3();
const _vBow = new THREE.Vector3();
const _tmpObj = new THREE.Object3D();
const _tmpColor = new THREE.Color();

// Shared noise helper injected into procedural GLSL shaders.
const GLSL_NOISE = /* glsl */ `
float hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}
float fbm(vec2 p) {
  float value = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 4; i++) {
    value += amp * vnoise(p);
    p *= 2.04;
    amp *= 0.5;
  }
  return value;
}
`;

function createStudioEnvironment() {
  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 512;
  const ctx = canvas.getContext("2d");
  const base = ctx.createLinearGradient(0, 0, 0, 512);
  base.addColorStop(0, "#5c7a8e");
  base.addColorStop(0.24, "#233a49");
  base.addColorStop(0.58, "#14222c");
  base.addColorStop(1, "#080d12");
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 1024, 512);
  const panels = [
    [120, 62, 160, 96], [390, 26, 98, 152],
    [710, 52, 168, 110], [920, 232, 62, 134]
  ];
  for (const [x, y, w, h] of panels) {
    const halo = ctx.createRadialGradient(x + w * 0.5, y + h * 0.5, 4, x + w * 0.5, y + h * 0.5, Math.max(w, h) * 1.25);
    halo.addColorStop(0, "rgba(225,247,255,0.52)");
    halo.addColorStop(1, "rgba(110,185,220,0)");
    ctx.fillStyle = halo;
    ctx.fillRect(x - w, y - h, w * 3, h * 3);
    ctx.fillStyle = "rgba(240,250,255,0.92)";
    ctx.fillRect(x, y, w, h);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

function createSoftGlowTexture(innerColor = "rgba(255,255,255,0.9)", outerColor = "rgba(140,210,255,0.0)") {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(size * 0.5, size * 0.5, 0, size * 0.5, size * 0.5, size * 0.5);
  g.addColorStop(0.0, innerColor);
  g.addColorStop(0.28, "rgba(255,255,255,0.42)");
  g.addColorStop(0.62, "rgba(180,220,255,0.10)");
  g.addColorStop(1.0, outerColor);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createAirRibbonMaterial(opacity = 0.55, streakScale = 1.0) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: opacity },
      uEnergy: { value: 0.5 },
      uStreakScale: { value: streakScale },
      uColorCore: { value: new THREE.Color("#effaff") },
      uColorEdge: { value: new THREE.Color("#68c4f5") }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      ${GLSL_NOISE}
      uniform float uTime;
      uniform float uOpacity;
      uniform float uEnergy;
      uniform float uStreakScale;
      uniform vec3 uColorCore;
      uniform vec3 uColorEdge;
      varying vec2 vUv;
      void main() {
        float across = vUv.y * 2.0 - 1.0;
        float softEdge = pow(max(0.0, 1.0 - across * across), 1.65);
        float endFade = smoothstep(0.0, 0.16, vUv.x) * (1.0 - smoothstep(0.72, 1.0, vUv.x));
        float flow = vUv.x * 5.5 * uStreakScale - uTime * (1.8 + uEnergy * 1.4);
        float n = fbm(vec2(flow, vUv.y * 4.5 + uTime * 0.25));
        float streaks = pow(smoothstep(0.18, 0.92, sin(vUv.y * 14.0 + n * 3.8 + uTime * 0.6) * 0.5 + 0.5), 1.4);
        float wisps = mix(0.45, 1.0, streaks) * mix(0.55, 1.0, n);
        float alpha = softEdge * endFade * wisps * uOpacity;
        vec3 col = mix(uColorEdge, uColorCore, softEdge * (0.45 + 0.55 * streaks));
        gl_FragColor = vec4(col * (0.9 + 0.45 * uEnergy), clamp(alpha, 0.0, 1.0));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `
  });
}

function createWaterRibbonMaterial(mode = "main") {
  const isSheath = mode === "sheath";
  const isCrest = mode === "crest";
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: isCrest ? THREE.AdditiveBlending : THREE.NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: isCrest ? 0.72 : isSheath ? 0.32 : 0.86 },
      uEnergy: { value: 0.5 },
      uColorDeep: { value: new THREE.Color("#0b5882") },
      uColorMid: { value: new THREE.Color("#22b5dc") },
      uColorFoam: { value: new THREE.Color("#e8ffff") }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      ${GLSL_NOISE}
      uniform float uTime;
      uniform float uOpacity;
      uniform float uEnergy;
      uniform vec3 uColorDeep;
      uniform vec3 uColorMid;
      uniform vec3 uColorFoam;
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        float across = vUv.y * 2.0 - 1.0;
        float body = sqrt(max(0.0, 1.0 - across * across));
        float endFade = smoothstep(0.0, 0.08, vUv.x) * (1.0 - smoothstep(0.84, 1.0, vUv.x));
        float flow = vUv.x * 6.5 - uTime * (2.6 + uEnergy * 1.8);
        float causticA = fbm(vec2(flow, vUv.y * 5.0 + sin(uTime * 0.9) * 0.35));
        float causticB = fbm(vec2(flow * 1.7 + 3.1, vUv.y * 8.2 - uTime * 0.6));
        float caustics = smoothstep(0.42, 0.88, causticA * 0.65 + causticB * 0.55);
        float rim = pow(1.0 - abs(dot(normalize(vNormalView), normalize(vViewDir))), 2.2);
        float crest = smoothstep(0.32, 0.92, vUv.y) * smoothstep(0.28, 0.85, causticA + 0.15);
        ${isCrest ? `
          float ridge = pow(max(0.0, 1.0 - abs(across - 0.18) * 1.45), 2.1);
          float sparkle = smoothstep(0.48, 0.92, causticB);
          float alpha = ridge * endFade * (0.45 + 0.55 * caustics) * uOpacity;
          vec3 col = mix(uColorMid, uColorFoam, 0.55 + 0.45 * sparkle);
          gl_FragColor = vec4(col * 1.15, clamp(alpha, 0.0, 1.0));
        ` : isSheath ? `
          float sheathEdge = pow(max(0.0, 1.0 - across * across), 1.35);
          float alpha = sheathEdge * endFade * (0.55 + 0.45 * causticA) * uOpacity;
          vec3 col = mix(uColorMid, uColorFoam, rim * 0.5 + caustics * 0.3);
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
        ` : `
          float alpha = smoothstep(0.02, 0.32, body) * endFade * uOpacity;
          vec3 col = mix(uColorDeep, uColorMid, body * 0.72 + causticA * 0.35);
          col = mix(col, uColorFoam, clamp(caustics * 0.46 + crest * 0.58 + rim * 0.42, 0.0, 1.0));
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
        `}
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `
  });
}

function createFireRibbonMaterial(layer = 0) {
  const isCore = layer === 2;
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: isCore ? THREE.AdditiveBlending : THREE.NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0.5 },
      uSeed: { value: layer * 13.7 + 1.3 },
      uOpacity: { value: isCore ? 0.58 : layer === 1 || layer === 3 ? 0.72 : 0.68 }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      ${GLSL_NOISE}
      uniform float uTime;
      uniform float uIntensity;
      uniform float uSeed;
      uniform float uOpacity;
      varying vec2 vUv;
      void main() {
        float u = vUv.x;
        float v = vUv.y * 2.0 - 1.0;
        // Turbulent upward/forward flame advection
        float speed = 3.2 + uIntensity * 2.4;
        vec2 nUv = vec2(v * 2.4 + uSeed, u * 4.2 - uTime * speed);
        float n1 = fbm(nUv);
        float n2 = fbm(nUv * 2.2 + vec2(4.2, -uTime * 1.5));
        float turb = n1 * 0.62 + n2 * 0.38;

        // Taper shape widens briefly at base then sharpens into licking tips
        float shape = (1.0 - smoothstep(0.08, 0.96, u)) * (0.68 + 0.48 * sin(min(u * 2.4, 1.0) * 1.5708));
        float edge = abs(v) + (turb - 0.46) * (0.55 + u * 0.85);
        float mask = 1.0 - smoothstep(max(0.04, shape * 0.36), max(0.16, shape * 1.02), edge);
        float tipErode = 1.0 - smoothstep(0.38, 0.98, u + (0.52 - turb) * 0.45);
        float baseFade = smoothstep(0.0, 0.14, u);
        float alpha = mask * tipErode * baseFade * uOpacity * (0.6 + 0.4 * uIntensity);

        // Rich blackbody temperature gradient without clipping to white
        float coreWeight = ${isCore ? "0.42" : "0.08"};
        float heat = clamp((1.0 - u * 0.95) * (1.0 - abs(v) * 0.85) + (turb - 0.5) * 0.46 + coreWeight, 0.0, 1.0);
        vec3 soot = vec3(0.28, 0.03, 0.01);
        vec3 crimson = vec3(0.76, 0.09, 0.02);
        vec3 orange = vec3(1.0, 0.30, 0.03);
        vec3 gold = vec3(1.0, 0.64, 0.10);
        vec3 hot = vec3(1.0, 0.92, 0.55);
        vec3 col = mix(soot, crimson, smoothstep(0.04, 0.28, heat));
        col = mix(col, orange, smoothstep(0.24, 0.56, heat));
        col = mix(col, gold, smoothstep(0.54, 0.82, heat));
        col = mix(col, hot, smoothstep(0.78, 0.99, heat));
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `
  });
}

function createTrailMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 0 },
      uColorCore: { value: new THREE.Color("#f0fbff") },
      uColorOuter: { value: new THREE.Color("#6fcfff") }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      ${GLSL_NOISE}
      uniform float uTime;
      uniform float uOpacity;
      uniform vec3 uColorCore;
      uniform vec3 uColorOuter;
      varying vec2 vUv;
      void main() {
        float across = vUv.y * 2.0 - 1.0;
        float soft = pow(max(0.0, 1.0 - across * across), 1.9);
        float headFade = smoothstep(0.0, 0.22, vUv.x) * (1.0 - smoothstep(0.88, 1.0, vUv.x));
        float shimmer = 0.72 + 0.28 * fbm(vec2(vUv.x * 8.0 - uTime * 3.0, vUv.y * 3.0));
        float alpha = soft * headFade * shimmer * uOpacity;
        vec3 col = mix(uColorOuter, uColorCore, soft * 0.78);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `
  });
}

function createShockwaveMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uProgress: { value: 0 },
      uColor: { value: new THREE.Color("#e8f7ff") },
      uOpacity: { value: 0 }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      ${GLSL_NOISE}
      uniform float uProgress;
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      void main() {
        vec2 p = vUv * 2.0 - 1.0;
        float r = length(p);
        float ringRadius = mix(0.18, 0.92, uProgress);
        float thickness = mix(0.16, 0.06, uProgress);
        float ring = exp(-pow((r - ringRadius) / thickness, 2.0));
        float noise = 0.72 + 0.38 * fbm(p * 4.5 + uProgress * 2.0);
        float alpha = ring * noise * (1.0 - smoothstep(0.5, 1.0, uProgress)) * uOpacity;
        if (r > 1.0) discard;
        gl_FragColor = vec4(uColor, clamp(alpha, 0.0, 1.0));
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `
  });
}

/**
 * Soft GPU-rendered point particle field (replaces bulky opaque icosahedra).
 * Zero per-frame allocations; all attributes live in pre-allocated typed arrays.
 */
class SoftParticleField {
  constructor(parent, capacity = 260) {
    this.capacity = capacity;
    this.cursor = 0;
    this.positions = new Float32Array(capacity * 3);
    this.colors = new Float32Array(capacity * 3);
    this.sizes = new Float32Array(capacity);
    this.alphas = new Float32Array(capacity);
    this.softness = new Float32Array(capacity);

    this.items = Array.from({ length: capacity }, () => ({
      px: 0, py: -1000, pz: 0,
      vx: 0, vy: 0, vz: 0,
      life: 0, maxLife: 1,
      baseSize: 12,
      gravity: 0, drag: 0.97,
      cr: 1, cg: 1, cb: 1,
      soft: 1.0,
      driftPhase: Math.random() * TAU
    }));

    this.geometry = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage);
    this.colAttr = new THREE.BufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1).setUsage(THREE.DynamicDrawUsage);
    this.alphaAttr = new THREE.BufferAttribute(this.alphas, 1).setUsage(THREE.DynamicDrawUsage);
    this.softAttr = new THREE.BufferAttribute(this.softness, 1).setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("position", this.posAttr);
    this.geometry.setAttribute("aColor", this.colAttr);
    this.geometry.setAttribute("aSize", this.sizeAttr);
    this.geometry.setAttribute("aAlpha", this.alphaAttr);
    this.geometry.setAttribute("aSoftness", this.softAttr);

    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) }
      },
      vertexShader: /* glsl */ `
        attribute vec3 aColor;
        attribute float aSize;
        attribute float aAlpha;
        attribute float aSoftness;
        uniform float uPixelRatio;
        varying vec3 vColor;
        varying float vAlpha;
        varying float vSoftness;
        void main() {
          vColor = aColor;
          vAlpha = aAlpha;
          vSoftness = aSoftness;
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          float dist = max(1.0, -mvPos.z);
          gl_PointSize = aSize * uPixelRatio * (16.0 / dist);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vColor;
        varying float vAlpha;
        varying float vSoftness;
        void main() {
          vec2 c = gl_PointCoord * 2.0 - 1.0;
          float d = length(c);
          if (d > 1.0) discard;
          // Crisp droplets (low softness) vs airy mist/dust puffs (high softness)
          float glow = pow(1.0 - d, mix(1.0, 2.4, vSoftness));
          float core = exp(-d * d * mix(8.0, 3.0, vSoftness));
          float alpha = clamp(mix(core, glow, vSoftness * 0.72) * vAlpha, 0.0, 1.0);
          gl_FragColor = vec4(vColor, alpha);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    parent.add(this.points);
    this.palette = PALETTES.air.map(asColor);
  }

  setElement(element) {
    this.palette = PALETTES[element].map(asColor);
  }

  emit(count, origin, direction, options = {}) {
    const spread = options.spread ?? 0.35;
    const speed = options.speed ?? 1.4;
    const life = options.life ?? 0.8;
    const gravity = options.gravity ?? 0;
    const drag = options.drag ?? 0.965;
    const lift = options.lift ?? 0;
    const sizeMin = options.sizeMin ?? 7;
    const sizeMax = options.sizeMax ?? 18;
    const soft = options.softness ?? 0.72;
    const palette = options.palette || this.palette;

    _vDir.copy(direction);
    if (_vDir.lengthSq() < 1e-5) _vDir.set(0, 1, 0);
    _vDir.normalize();
    _vSide.set(-_vDir.y, _vDir.x, 0.12).normalize();

    for (let n = 0; n < count; n++) {
      const p = this.items[this.cursor];
      this.cursor = (this.cursor + 1) % this.capacity;
      const rx = (Math.random() - 0.5) * 2;
      const ry = (Math.random() - 0.5) * 2;
      const rz = (Math.random() - 0.5) * 2;
      p.px = origin.x + rx * spread;
      p.py = origin.y + ry * spread;
      p.pz = origin.z + rz * (options.depthSpread ?? 0.3);
      const spd = speed * (0.35 + Math.random() * 0.95);
      p.vx = _vDir.x * spd + _vSide.x * rx * speed * 0.55;
      p.vy = _vDir.y * spd + _vSide.y * ry * speed * 0.55 + lift;
      p.vz = _vDir.z * spd + rz * speed * 0.28;
      p.life = life * (0.65 + Math.random() * 0.75);
      p.maxLife = p.life;
      p.baseSize = sizeMin + Math.random() * (sizeMax - sizeMin);
      p.gravity = gravity;
      p.drag = drag;
      p.soft = soft;
      const c = palette[Math.floor(Math.random() * palette.length)];
      p.cr = c.r;
      p.cg = c.g;
      p.cb = c.b;
    }
  }

  update(dt, time, fadeMultiplier = 1.0) {
    const safeDt = clamp(dt, 0, 0.05);
    for (let i = 0; i < this.capacity; i++) {
      const p = this.items[i];
      const i3 = i * 3;
      if (p.life > 0) {
        p.life -= safeDt;
        const lifeT = clamp(p.life / p.maxLife, 0, 1);
        const dragStep = Math.pow(p.drag, safeDt * 60);
        p.vy += p.gravity * safeDt;
        p.vx *= dragStep;
        p.vy *= dragStep;
        p.vz *= dragStep;
        // Gentle curl drift for organic suspension
        p.px += (p.vx + Math.sin(time * 2.4 + p.driftPhase) * 0.12) * safeDt;
        p.py += p.vy * safeDt;
        p.pz += (p.vz + Math.cos(time * 1.9 + p.driftPhase) * 0.08) * safeDt;

        this.positions[i3] = p.px;
        this.positions[i3 + 1] = p.py;
        this.positions[i3 + 2] = p.pz;
        const fadeIn = smoothstep(1.0, 0.85, lifeT);
        const fadeOut = smoothstep(0.0, 0.42, lifeT);
        const alpha = fadeIn * fadeOut * fadeMultiplier * 0.72;
        this.colors[i3] = p.cr;
        this.colors[i3 + 1] = p.cg;
        this.colors[i3 + 2] = p.cb;
        this.sizes[i] = p.baseSize * (0.45 + 0.75 * (1.0 - lifeT * 0.45));
        this.alphas[i] = alpha;
        this.softness[i] = p.soft;
      } else {
        this.positions[i3 + 1] = -1000;
        this.sizes[i] = 0;
        this.alphas[i] = 0;
      }
    }
    this.posAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
    this.softAttr.needsUpdate = true;
  }

  clear() {
    for (let i = 0; i < this.capacity; i++) this.items[i].life = 0;
  }

  dispose() {
    this.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * Reusable zero-allocation ribbon mesh driven by twist-free parallel transport frames.
 */
class RibbonMesh {
  constructor(parent, segments, material, name) {
    this.segments = segments;
    this.geometry = new THREE.BufferGeometry();
    const vertCount = (segments + 1) * 2;
    this.posArray = new Float32Array(vertCount * 3);
    this.normArray = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const indices = new Uint16Array(segments * 6);
    for (let i = 0; i <= segments; i++) {
      const u = i / segments;
      uvs[i * 4] = u;
      uvs[i * 4 + 1] = 0;
      uvs[i * 4 + 2] = u;
      uvs[i * 4 + 3] = 1;
      if (i < segments) {
        const a = i * 2;
        const idx = i * 6;
        indices[idx] = a;
        indices[idx + 1] = a + 1;
        indices[idx + 2] = a + 2;
        indices[idx + 3] = a + 1;
        indices[idx + 4] = a + 3;
        indices[idx + 5] = a + 2;
      }
    }
    this.posAttr = new THREE.BufferAttribute(this.posArray, 3).setUsage(THREE.DynamicDrawUsage);
    this.normAttr = new THREE.BufferAttribute(this.normArray, 3).setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("position", this.posAttr);
    this.geometry.setAttribute("normal", this.normAttr);
    this.geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geometry.setIndex(new THREE.BufferAttribute(indices, 1));

    this.mesh = new THREE.Mesh(this.geometry, material);
    this.mesh.name = name;
    this.mesh.frustumCulled = false;
    parent.add(this.mesh);

    // Pre-allocated control-point buffer for zero-GC updates.
    this.points = Array.from({ length: segments + 1 }, () => ({ x: 0, y: 0, z: 0 }));
    this.tangents = Array.from({ length: segments + 1 }, () => new THREE.Vector3());
    this.normals = Array.from({ length: segments + 1 }, () => new THREE.Vector3());
    this.binormals = Array.from({ length: segments + 1 }, () => new THREE.Vector3());
  }

  get material() { return this.mesh.material; }
  get visible() { return this.mesh.visible; }
  set visible(v) { this.mesh.visible = v; }

  update(width, widthProfile, billboardBlend = 0.55) {
    const pts = this.points;
    const n = pts.length;
    computeParallelTransportFramesInto(pts, this.tangents, this.normals, this.binormals, FRAME_UP);
    const tangents = this.tangents, binormals = this.binormals, normals = this.normals;
    const pos = this.posArray;
    const norm = this.normArray;

    for (let i = 0; i < n; i++) {
      const u = i / (n - 1);
      const p = pts[i];
      const t = tangents[i];
      const ptB = binormals[i];
      const ptN = normals[i];

      // Optional soft camera-facing blend prevents thin ribbons from vanishing edge-on
      let bx = ptB.x, by = ptB.y, bz = ptB.z;
      let nx = ptN.x, ny = ptN.y, nz = ptN.z;
      if (billboardBlend > 0) {
        // camSide = normalize(tangent × (0, 0, 1))
        let cx = t.y;
        let cy = -t.x;
        let cz = 0;
        const cLen = Math.hypot(cx, cy);
        if (cLen > 1e-4) {
          cx /= cLen;
          cy /= cLen;
          // Align sign with parallel transport binormal to prevent 180° flips
          if (cx * bx + cy * by < 0) {
            cx = -cx;
            cy = -cy;
          }
          bx = bx * (1 - billboardBlend) + cx * billboardBlend;
          by = by * (1 - billboardBlend) + cy * billboardBlend;
          bz = bz * (1 - billboardBlend);
          const bLen = Math.hypot(bx, by, bz) || 1;
          bx /= bLen; by /= bLen; bz /= bLen;
          // Recompute normal = binormal × tangent
          nx = by * t.z - bz * t.y;
          ny = bz * t.x - bx * t.z;
          nz = bx * t.y - by * t.x;
          const nLen = Math.hypot(nx, ny, nz) || 1;
          nx /= nLen; ny /= nLen; nz /= nLen;
        }
      }

      const half = width * (widthProfile ? widthProfile(u) : Math.sin(Math.PI * u));
      const k = i * 6;
      pos[k] = p.x + bx * half;
      pos[k + 1] = p.y + by * half;
      pos[k + 2] = p.z + bz * half;
      pos[k + 3] = p.x - bx * half;
      pos[k + 4] = p.y - by * half;
      pos[k + 5] = p.z - bz * half;

      norm[k] = nx; norm[k + 1] = ny; norm[k + 2] = nz;
      norm[k + 3] = nx; norm[k + 4] = ny; norm[k + 5] = nz;
    }
    this.posAttr.needsUpdate = true;
    this.normAttr.needsUpdate = true;
  }

  dispose() {
    this.geometry.dispose();
    this.mesh.material.dispose();
  }
}

function makeRockMesh(seed, color, detail = 1) {
  let state = seed >>> 0;
  const random = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const geometry = new THREE.DodecahedronGeometry(0.28 + random() * 0.14, detail);
  const pos = geometry.getAttribute("position");
  const sx = 0.8 + random() * 0.55;
  const sy = 0.65 + random() * 0.72;
  const sz = 0.7 + random() * 0.48;
  // Deterministic vertex perturbation for crisp angular geological silhouettes.
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const facet = 0.82 + 0.34 * Math.abs(Math.sin(x * 7.3 + y * 5.1 + seed) * Math.cos(z * 6.7 + seed * 0.3));
    pos.setXYZ(i, x * sx * facet, y * sy * facet, z * sz * facet);
  }
  geometry.computeVertexNormals();
  const material = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.86,
    metalness: 0.08,
    flatShading: true,
    transparent: true,
    opacity: 1
  });
  return new THREE.Mesh(geometry, material);
}

// Reusable organic width profiles
const PROFILE_AIR = u => Math.pow(Math.max(0.02, Math.sin(Math.PI * u)), 0.82);
const PROFILE_WATER_MAIN = u => (0.35 + 0.65 * Math.pow(Math.sin(Math.PI * clamp(u * 0.94 + 0.04, 0, 1)), 0.65)) * (1.0 - smoothstep(0.76, 1.0, u) * 0.72);
const PROFILE_WATER_CREST = u => Math.sin(Math.PI * u) * 0.85;
const PROFILE_FIRE = u => (1.0 - smoothstep(0.18, 1.0, u)) * (0.55 + 0.45 * Math.sin(Math.min(u * 2.8, 1.0) * Math.PI * 0.5));
const PROFILE_TRAIL = u => Math.pow(Math.max(0.01, Math.sin(Math.PI * u)), 0.62) * (0.35 + 0.65 * u);

class HandEffect {
  constructor(scene, id, quality, sharedGlowTex) {
    this.id = id;
    this.quality = quality;
    this.root = new THREE.Group();
    this.root.name = "hand-effect-" + id;
    scene.add(this.root);

    this.motionTrailGroup = new THREE.Group();
    this.motionTrailGroup.name = "motion-trail-" + id;
    scene.add(this.motionTrailGroup);

    this.element = null;
    this.previousElement = null;
    this.elementTransitionAge = 1;
    this.lastSeen = 0;
    this.fade = 1;
    this.castAge = 10;
    this.castPower = 0;
    this.lastCastStyle = "release";
    this.spin = 0;
    this.energy = 0;
    this.fireIntensity = 0.25;
    this.waterMomentum = new THREE.Vector3(0, 1, 0);
    this.airMomentum = new THREE.Vector3(0, 1, 0);
    this.lastDir = new THREE.Vector3(0, 1, 0);

    // Subtle focal glow sprite (replaces rigid glossy marble + sci-fi torus ring)
    this.glowSprite = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: sharedGlowTex,
        color: "#a8e7ff",
        transparent: true,
        opacity: 0.28,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );
    this.glowSprite.scale.setScalar(0.85);
    this.root.add(this.glowSprite);

    const pCap = quality === "high" ? 320 : quality === "low" ? 130 : 220;
    this.particles = new SoftParticleField(this.root, pCap);

    // Soft shader-driven ground/air shockwave
    this.shock = new THREE.Mesh(
      new THREE.PlaneGeometry(3.6, 3.6),
      createShockwaveMaterial()
    );
    this.shock.visible = false;
    this.root.add(this.shock);

    this.groups = {
      air: new THREE.Group(),
      water: new THREE.Group(),
      fire: new THREE.Group(),
      earth: new THREE.Group()
    };
    Object.entries(this.groups).forEach(([k, g]) => {
      g.name = k + "-bending";
      this.root.add(g);
    });

    this._buildAir();
    this._buildWater();
    this._buildFire();
    this._buildEarth();

    // Persistent world-space bending path ribbon
    this.motionTrailCore = new RibbonMesh(this.motionTrailGroup, 48, createTrailMaterial(), "bending-path-core");
    this.motionTrailCore.visible = false;
    // Fixed-size scratch buffers: no per-frame spline/Vector3 allocations.
    this.trailControlPoints = Array.from({ length: 24 }, () => new THREE.Vector3());
    this.trailCumulative = new Float32Array(40);

    this.setElement("air");
  }

  _buildAir() {
    const g = this.groups.air;
    this.airRibbons = [
      new RibbonMesh(g, 56, createAirRibbonMaterial(0.76, 1.15), "air-stream-core"),
      new RibbonMesh(g, 56, createAirRibbonMaterial(0.54, 0.85), "air-stream-mid"),
      new RibbonMesh(g, 48, createAirRibbonMaterial(0.36, 1.55), "air-stream-outer")
    ];
    this.airVortexBands = [
      new RibbonMesh(g, 48, createAirRibbonMaterial(0.46, 0.7), "air-vortex-band-a"),
      new RibbonMesh(g, 48, createAirRibbonMaterial(0.34, 1.05), "air-vortex-band-b")
    ];
  }

  _buildWater() {
    const g = this.groups.water;
    this.waterMain = new RibbonMesh(g, 64, createWaterRibbonMaterial("main"), "water-current");
    this.waterSheath = new RibbonMesh(g, 64, createWaterRibbonMaterial("sheath"), "water-sheath");
    this.waterCrest = new RibbonMesh(g, 64, createWaterRibbonMaterial("crest"), "water-crest");
    this.waterSecondary = new RibbonMesh(g, 48, createWaterRibbonMaterial("main"), "water-secondary");

    this.waterOrb = new THREE.Group();
    g.add(this.waterOrb);
    this.waterOrbCore = new THREE.Mesh(
      new THREE.SphereGeometry(0.24, 28, 22),
      new THREE.MeshPhysicalMaterial({
        color: "#6be5ff",
        emissive: "#0d7496",
        emissiveIntensity: 0.45,
        roughness: 0.06,
        metalness: 0.04,
        clearcoat: 1,
        clearcoatRoughness: 0.03,
        transparent: true,
        opacity: 0.76,
        depthWrite: false
      })
    );
    this.waterOrb.add(this.waterOrbCore);

    this.waterDropletCount = 8;
    this.waterDropletGeometry = new THREE.SphereGeometry(0.043, 12, 10);
    this.waterDropletMaterial = new THREE.MeshPhysicalMaterial({
      color: "#ffffff", emissive: "#1480a0", emissiveIntensity: 0.25,
      roughness: 0.04, clearcoat: 1, transparent: true,
      opacity: 0.85, depthWrite: false
    });
    this.waterDroplets = new THREE.InstancedMesh(
      this.waterDropletGeometry, this.waterDropletMaterial, this.waterDropletCount
    );
    this.waterDroplets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.waterDropletDummy = new THREE.Object3D();
    for (let i = 0; i < this.waterDropletCount; i++) {
      this.waterDroplets.setColorAt(i, new THREE.Color(i % 2 ? "#c7fbff" : "#4cd6f0"));
    }
    if (this.waterDroplets.instanceColor) this.waterDroplets.instanceColor.needsUpdate = true;
    g.add(this.waterDroplets);
  }

  _buildFire() {
    const g = this.groups.fire;
    this.fireRibbons = Array.from({ length: 5 }, (_, i) =>
      new RibbonMesh(g, 48, createFireRibbonMaterial(i), "fire-tongue-" + i)
    );
  }

  _buildEarth() {
    const g = this.groups.earth;
    const rockColors = ["#8e6a47", "#b99262", "#695542", "#c8a97e", "#6d7d5e", "#7c6148"];
    this.rocks = [];
    for (let i = 0; i < 11; i++) {
      const mesh = makeRockMesh(1907 + i * 71 + this.id * 97, rockColors[i % rockColors.length], i < 4 ? 1 : 0);
      g.add(mesh);
      this.rocks.push({
        mesh,
        angle: i * TAU / 11,
        radius: 1.05 + (i % 4) * 0.36,
        heightOffset: ((i % 3) - 1) * 0.48,
        size: i < 3 ? 0.95 + i * 0.12 : 0.48 + (i % 4) * 0.14,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        launched: false,
        phase: i * 1.618,
        mass: i < 3 ? 1.55 : 0.75 + (i % 3) * 0.32
      });
    }
    this.earthShock = new THREE.Mesh(
      new THREE.PlaneGeometry(5.2, 5.2),
      createShockwaveMaterial()
    );
    this.earthShock.rotation.x = -Math.PI * 0.42;
    this.earthShock.position.y = -0.85;
    this.earthShock.visible = false;
    g.add(this.earthShock);
  }

  setElement(element) {
    if (!PALETTES[element] || element === this.element) return;
    this.previousElement = this.element;
    this.element = element;
    this.elementTransitionAge = 0;
    Object.entries(this.groups).forEach(([name, group]) => {
      group.visible = name === element || name === this.previousElement;
    });
    this.particles.setElement(element);
    this.glowSprite.material.color.set(PALETTES[element][1]);
    this.motionTrailCore.material.uniforms.uColorCore.value.set(PALETTES[element][2]);
    this.motionTrailCore.material.uniforms.uColorOuter.value.set(PALETTES[element][1]);
  }

  update(hand, element, dt, time) {
    this.setElement(element);
    this.root.visible = true;
    this.motionTrailGroup.visible = true;
    this.lastSeen = time;
    this.fade = damp(this.fade, 1.0, 10.0, dt);

    const p = hand.position;
    const predicted = predictPosition(
      [p.x, p.y, p.z],
      [hand.velocity?.x || 0, hand.velocity?.y || 0, hand.velocity?.z || 0],
      0.022,
      0.16
    );
    // Keep root axis-aligned with world space (NO double-rotation bug!).
    this.root.position.set(predicted[0], predicted[1], predicted[2]);
    this.root.rotation.set(0, 0, 0);

    const speed = hand.speed || 0;
    const speedN = clamp(speed / 5.2, 0, 1);
    const charge = clamp(hand.charge || 0, 0, 1);
    const circular = clamp(hand.circularStrength || 0, 0, 1);
    const twoHandVel = hand.twoHandVelocity || 0;
    const bodyDrive = clamp(hand.bodyDrive || 0, 0, 1);

    this.energy = damp(this.energy, Math.max(speedN * 0.65, charge * 0.9, bodyDrive * 0.3, hand.castEvent ? 1 : 0), 5.8, dt);
    this.castPower = damp(this.castPower, 0, 2.5, dt);
    this.castAge += dt;
    this.spin += (hand.angularVelocity || 0) * dt;

    if (hand.direction && hand.direction.lengthSq() > 1e-4) {
      _vA.copy(hand.direction).normalize();
      this.lastDir.lerp(_vA, 1 - Math.exp(-dt * 13.0));
      this.lastDir.normalize();
    }
    // Separate delayed fluid/air momentum vectors so streams whip with lag & follow-through.
    const waterLag = 1 - Math.exp(-dt * 4.2);
    this.waterMomentum.lerp(this.lastDir, waterLag).normalize();
    const airLag = 1 - Math.exp(-dt * 6.0);
    this.airMomentum.lerp(this.lastDir, airLag).normalize();

    this._updateElementTransition(dt);

    // Subtle focal glow at the hand center
    const glowScale = element === "earth"
      ? 0.45 + charge * 0.35
      : 0.72 + charge * 0.65 + this.energy * 0.25 + Math.sin(time * 3.8 + this.id) * 0.05;
    this.glowSprite.scale.setScalar(glowScale);
    this.glowSprite.material.opacity = (element === "earth" ? 0.14 : 0.22 + this.energy * 0.24) * this.fade;

    if (hand.castEvent) {
      this.castAge = 0;
      this.lastCastStyle = hand.castStyle || "release";
      this.castPower = Math.max(this.castPower, hand.castStrength || charge || 0.45);
      this.shock.material.uniforms.uColor.value.set(PALETTES[element][1]);
      this.shock.visible = true;
      const emitCount = element === "earth" ? 36 : element === "fire" ? 42 : 28;
      this.particles.emit(emitCount, _vMid.set(0, 0, 0), this.lastDir, {
        speed: 1.8 + this.castPower * 2.8,
        spread: 0.28,
        depthSpread: 0.5,
        life: element === "fire" ? 0.85 : 0.95,
        gravity: element === "fire" ? 1.4 : element === "earth" ? -2.2 : -0.15,
        sizeMin: element === "earth" ? 16 : 8,
        sizeMax: element === "earth" ? 34 : 20,
        softness: element === "water" ? 0.38 : 0.85
      });
      if (element === "earth") {
        this.rocks.forEach((rock, i) => {
          rock.launched = true;
          if (this.lastCastStyle === "slam") {
            rock.pos.y = -0.85;
            rock.vel.set(
              (Math.cos(rock.angle) * 0.65) + this.lastDir.x * 0.35,
              2.6 + (i % 4) * 0.42 + this.castPower * 0.75,
              Math.sin(rock.angle) * 0.45
            );
          } else {
            rock.vel.copy(this.lastDir).multiplyScalar(2.1 + (i % 3) * 0.48);
            rock.vel.y += 1.0 + (i % 4) * 0.18;
          }
        });
      }
    }

    if (this.castAge < 0.72) {
      const t = clamp(this.castAge / 0.72, 0, 1);
      this.shock.visible = element !== "earth";
      this.shock.material.uniforms.uProgress.value = t;
      this.shock.material.uniforms.uOpacity.value = (element === "fire" ? 0.26 : 0.34) * this.fade;
      this.shock.scale.setScalar(0.85 + t * 0.95);
    } else {
      this.shock.visible = false;
    }

    // Continuous element-specific particle emission
    if (element === "air" && (speedN > 0.08 || circular > 0.25)) {
      this.particles.emit(2, _vMid.set(0, 0, 0), this.airMomentum, {
        speed: 0.6 + speedN * 1.4,
        spread: 0.65,
        life: 0.95,
        sizeMin: 5,
        sizeMax: 12,
        softness: 0.92,
        palette: [asColor("#e5f8ff"), asColor("#92d7ff")]
      });
    } else if (element === "water" && (speedN > 0.08 || charge > 0.12)) {
      this.particles.emit(2, _vMid.set(0, 0, 0), this.waterMomentum, {
        speed: 0.55 + speedN * 1.15,
        spread: 0.45,
        life: 0.85,
        gravity: -0.9,
        sizeMin: 6,
        sizeMax: 13,
        softness: 0.32,
        palette: [asColor("#e6ffff"), asColor("#6ce8ff"), asColor("#26b4db")]
      });
    } else if (element === "fire") {
      const count = speedN > 0.25 ? 4 : 1;
      this.particles.emit(count, _vMid.set(0, 0, 0), _vUp, {
        speed: 0.8 + speedN * 1.6,
        spread: 0.22 + speedN * 0.2,
        life: 0.68,
        gravity: 1.5,
        sizeMin: 5,
        sizeMax: 11,
        softness: 0.55,
        palette: [asColor("#fff2a8"), asColor("#ff9b2e"), asColor("#ff4f1e")]
      });
    } else if (element === "earth" && (speedN > 0.14 || this.lastCastStyle === "slam" && this.castAge < 0.7)) {
      this.particles.emit(2, _vMid.set(0, -0.55, 0), _vUp, {
        speed: 0.45 + speedN * 0.8,
        spread: 0.9,
        life: 1.05,
        gravity: 0.25,
        sizeMin: 18,
        sizeMax: 36,
        softness: 0.95,
        palette: [asColor("#b89a70"), asColor("#8a7052"), asColor("#cbb696")]
      });
    }

    this._updateMotionTrail(hand, element, speedN, charge, time);
    if (element === "air") this._updateAir(hand, dt, time, speedN, circular, twoHandVel);
    if (element === "water") this._updateWater(hand, dt, time, speedN, charge, circular);
    if (element === "fire") this._updateFire(hand, dt, time, speedN, charge, circular);
    if (element === "earth") this._updateEarth(hand, dt, time, speedN, twoHandVel);
    this.particles.update(dt, time, this.fade);
  }

  fadeOut(dt, time) {
    this.fade = damp(this.fade, 0, 4.2, dt);
    this.glowSprite.material.opacity = 0.2 * this.fade;
    this.motionTrailCore.material.uniforms.uOpacity.value *= Math.pow(0.88, dt * 60);
    this.particles.update(dt, time, this.fade);
    if (this.fade < 0.04) {
      this.root.visible = false;
      this.motionTrailGroup.visible = false;
    }
    return this.fade;
  }

  _updateElementTransition(dt) {
    this.elementTransitionAge = Math.min(0.32, this.elementTransitionAge + dt);
    const t = smoothstep(0, 0.32, this.elementTransitionAge);
    Object.entries(this.groups).forEach(([name, group]) => {
      if (name === this.element) {
        group.visible = true;
        group.scale.setScalar(0.84 + 0.16 * t);
      } else if (name === this.previousElement && t < 1) {
        group.visible = true;
        group.scale.setScalar(1 - 0.22 * t);
      } else {
        group.visible = false;
        group.scale.setScalar(1);
      }
    });
    if (t >= 1) this.previousElement = null;
  }

  _updateMotionTrail(hand, element, speedN, charge, time) {
    const samples = hand.motionTrail;
    if (!samples || samples.length < 3 || (speedN < 0.03 && charge < 0.06 && this.castAge > 0.6)) {
      this.motionTrailCore.visible = false;
      return;
    }

    // Resample by travelled distance, not array index. Camera inference cadence
    // and the tracker's distance threshold are not perfectly uniform.
    const count = Math.min(samples.length, this.trailCumulative.length);
    const start = samples.length - count;
    const cumulative = this.trailCumulative;
    cumulative[0] = 0;
    for (let i = 1; i < count; i++) {
      cumulative[i] = cumulative[i - 1] +
        samples[start + i].distanceTo(samples[start + i - 1]);
    }
    const totalLength = cumulative[count - 1];
    if (totalLength < 0.025) {
      this.motionTrailCore.visible = false;
      return;
    }

    const controls = this.trailControlPoints;
    for (let i = 0; i < controls.length; i++) {
      const distance = totalLength * (i / (controls.length - 1));
      let right = 1;
      while (right < count - 1 && cumulative[right] < distance) right++;
      const segmentLength = Math.max(cumulative[right] - cumulative[right - 1], 1e-6);
      const alpha = clamp((distance - cumulative[right - 1]) / segmentLength, 0, 1);
      controls[i].copy(samples[start + right - 1]).lerp(samples[start + right], alpha);
    }

    const pts = this.motionTrailCore.points;
    sampleCatmullRomInto(controls, pts, 0.5);
    for (let i = 0; i < pts.length; i++) {
      const u = i / (pts.length - 1);
      const env = Math.sin(Math.PI * u);
      const wave = element === "water"
        ? Math.sin(u * TAU * 2.0 - time * 2.5) * 0.034 * env
        : element === "air"
          ? Math.sin(u * TAU * 2.6 - time * 3.0) * 0.042 * env
          : 0;
      pts[i].y += wave;
      pts[i].z += Math.cos(u * TAU * 1.35 - time * 1.8) * 0.022 * env;
    }

    const widthScale = element === "air" ? 0.28 : element === "water" ? 0.24 : element === "fire" ? 0.18 : 0.08;
    const w = widthScale * (0.65 + speedN * 0.75 + charge * 0.35);
    this.motionTrailCore.update(w, PROFILE_TRAIL, 0.7);
    this.motionTrailCore.material.uniforms.uTime.value = time;
    const trailAlpha = element === "earth" ? 0.12 : element === "fire" ? 0.32 : 0.44;
    this.motionTrailCore.material.uniforms.uOpacity.value = clamp(trailAlpha * (0.45 + speedN * 0.8 + charge * 0.3), 0, trailAlpha) * this.fade;
    this.motionTrailCore.visible = element !== "earth" || speedN > 0.25;
  }

  _updateAir(hand, dt, time, speedN, circular, twoHandVel) {
    const turn = hand.circularDirection || 1;
    const dir = this.airMomentum;
    _vSide.set(-dir.y, dir.x, 0);
    if (_vSide.lengthSq() < 1e-4) _vSide.set(1, 0, 0);
    _vSide.normalize();
    const expand = clamp(1 + twoHandVel * 0.08, 0.72, 1.38);
    const upward = hand.velocity?.y > 1.2 && circular < 0.3;
    const vortexMode = circular > 0.24;
    const phase = time * (1.6 + speedN * 1.8 + circular * 1.1) * turn + this.spin * 0.25;

    this.airRibbons.forEach((ribbon, layer) => {
      const pts = ribbon.points;
      const n = pts.length;
      const layerPhase = phase + layer * 2.09;
      for (let i = 0; i < n; i++) {
        const u = i / (n - 1);
        if (vortexMode) {
          const a = layerPhase + u * TAU * (1.55 + layer * 0.28);
          const r = (0.34 + u * (1.35 + layer * 0.22 + speedN * 0.35 + this.castPower * 0.35)) * expand;
          pts[i].x = Math.cos(a) * r;
          pts[i].y = Math.sin(a) * r * (0.78 + layer * 0.08);
          pts[i].z = Math.sin(a * 1.5 - time * 2.0) * 0.36 * u + (layer - 1) * 0.16;
        } else if (upward) {
          const a = layerPhase + u * TAU * 1.85;
          const r = (0.28 + u * 0.95) * expand;
          pts[i].x = Math.cos(a) * r + Math.sin(u * 6.0 + layerPhase) * 0.08;
          pts[i].y = -0.85 + u * (2.6 + speedN * 1.1);
          pts[i].z = Math.sin(a) * r * 0.45;
        } else {
          const reach = (1.6 + speedN * 1.8 + this.castPower * 0.7) * expand;
          const spreadOffset = (layer - 1) * 0.32;
          const curl = Math.sin(u * TAU * 1.15 - layerPhase * 0.65) * (0.22 + speedN * 0.22) * Math.sin(Math.PI * u);
          pts[i].x = dir.x * u * reach + _vSide.x * (spreadOffset * Math.sin(Math.PI * u) + curl);
          pts[i].y = dir.y * u * reach + _vSide.y * (spreadOffset * Math.sin(Math.PI * u) + curl);
          pts[i].z = dir.z * u * reach + Math.cos(u * TAU * 1.3 + layerPhase) * 0.18 * Math.sin(Math.PI * u);
        }
      }
      ribbon.update((0.28 - layer * 0.04) * (0.9 + speedN * 0.4 + this.castPower * 0.25), PROFILE_AIR, upward ? 0.18 : 0.62);
      ribbon.material.uniforms.uTime.value = time;
      ribbon.material.uniforms.uEnergy.value = this.energy;
      ribbon.material.uniforms.uOpacity.value = (0.72 - layer * 0.16) * this.fade;
    });

    // Soft tilted vortex ribbons around the palm
    this.airVortexBands.forEach((band, idx) => {
      const pts = band.points;
      const n = pts.length;
      const tilt = idx === 0 ? 0.52 : -0.44;
      const rBase = (idx === 0 ? 0.92 : 1.32) * expand * (0.9 + speedN * 0.22 + circular * 0.18);
      for (let i = 0; i < n; i++) {
        const u = i / (n - 1);
        const a = phase * (idx === 0 ? 1.1 : -0.82) + u * TAU * 0.88;
        const r = rBase * (0.88 + 0.14 * Math.sin(u * TAU * 2.0 + time * 1.8));
        const x0 = Math.cos(a) * r;
        const y0 = Math.sin(a) * r;
        pts[i].x = x0;
        pts[i].y = y0 * Math.cos(tilt);
        pts[i].z = y0 * Math.sin(tilt);
      }
      band.update(0.16 + speedN * 0.06, PROFILE_AIR, 0.65);
      band.material.uniforms.uTime.value = time;
      band.material.uniforms.uEnergy.value = this.energy;
      band.material.uniforms.uOpacity.value = (0.48 - idx * 0.12) * (0.55 + circular * 0.45) * this.fade;
    });
  }

  _updateWater(hand, dt, time, speedN, charge, circular) {
    const turn = hand.circularDirection || 1;
    const dir = this.waterMomentum;
    _vSide.set(-dir.y, dir.x, 0);
    if (_vSide.lengthSq() < 1e-4) _vSide.set(1, 0, 0);
    _vSide.normalize();
    const spiralMode = circular > 0.25;
    const phase = time * (1.85 + speedN * 1.45 + circular * 0.9) * turn + this.spin * 0.15;
    const reach = 1.65 + speedN * 1.65 + charge * 0.75 + this.castPower * 0.85;

    const ptsMain = this.waterMain.points;
    const ptsSheath = this.waterSheath.points;
    const ptsCrest = this.waterCrest.points;
    const n = ptsMain.length;

    for (let i = 0; i < n; i++) {
      const u = i / (n - 1);
      let x, y, z;
      if (spiralMode) {
        const a = phase + u * TAU * (1.45 + circular * 0.95);
        const r = 0.22 + u * (0.85 + circular * 0.78 + charge * 0.25);
        x = Math.cos(a) * r;
        y = Math.sin(a) * r * 0.86;
        z = Math.sin(a * 1.3 - time * 1.8) * (0.08 + u * 0.26);
      } else {
        const env = Math.sin(Math.PI * u);
        const arch = Math.sin(u * Math.PI * 0.95) * (0.42 + speedN * 0.38);
        const wave = Math.sin(u * TAU * 0.85 - phase * 0.36) * (0.14 + speedN * 0.16) * env;
        x = dir.x * u * reach * 1.15 + _vSide.x * (arch * 0.38 + wave);
        y = dir.y * u * reach * 1.15 + _vSide.y * (arch * 0.38 + wave) + env * 0.48;
        z = dir.z * u * reach + Math.sin(u * TAU * 1.1 - time * 2.0) * (0.05 + u * 0.12);
      }
      ptsMain[i].x = x; ptsMain[i].y = y; ptsMain[i].z = z;
      ptsSheath[i].x = x; ptsSheath[i].y = y; ptsSheath[i].z = z - 0.04;
      ptsCrest[i].x = x + _vSide.x * 0.055;
      ptsCrest[i].y = y + _vSide.y * 0.055;
      ptsCrest[i].z = z + 0.075;
    }

    const baseWidth = (spiralMode ? 0.24 : 0.32) + speedN * 0.14 + charge * 0.08 + this.castPower * 0.08;
    this.waterMain.update(baseWidth, PROFILE_WATER_MAIN, 0.58);
    this.waterSheath.update(baseWidth * 1.42, PROFILE_WATER_MAIN, 0.62);
    this.waterCrest.update(baseWidth * 0.55, PROFILE_WATER_CREST, 0.68);

    // Secondary counter-arcing water whip for organic breakup
    const ptsSec = this.waterSecondary.points;
    for (let i = 0; i < ptsSec.length; i++) {
      const u = i / (ptsSec.length - 1);
      const env = Math.sin(Math.PI * u);
      const a = phase * 0.8 + u * TAU * 0.72 + Math.PI;
      if (spiralMode) {
        const r = 0.36 + u * (0.68 + circular * 0.55);
        ptsSec[i].x = Math.cos(a) * r;
        ptsSec[i].y = Math.sin(a) * r * 0.84;
        ptsSec[i].z = Math.cos(a) * 0.22;
      } else {
        ptsSec[i].x = dir.x * u * reach * 0.88 - _vSide.x * (0.18 + Math.sin(u * 4.2 + time * 2.2) * 0.12) * env;
        ptsSec[i].y = dir.y * u * reach * 0.88 - _vSide.y * (0.18 + Math.sin(u * 4.2 + time * 2.2) * 0.12) * env + env * 0.16;
        ptsSec[i].z = -0.14 + Math.cos(u * 4.8 - time * 1.9) * 0.1;
      }
    }
    this.waterSecondary.update(baseWidth * 0.58, PROFILE_WATER_MAIN, 0.58);

    [this.waterMain, this.waterSheath, this.waterCrest, this.waterSecondary].forEach(r => {
      r.material.uniforms.uTime.value = time;
      r.material.uniforms.uEnergy.value = this.energy;
    });
    this.waterMain.material.uniforms.uOpacity.value = (0.86 + speedN * 0.1) * this.fade;
    this.waterSheath.material.uniforms.uOpacity.value = 0.32 * this.fade;
    this.waterCrest.material.uniforms.uOpacity.value = 0.76 * this.fade;
    this.waterSecondary.material.uniforms.uOpacity.value = 0.68 * this.fade;

    // Compact water orb when charging or holding two-handed
    this.waterOrb.visible = charge > 0.08 || hand.twoHanded;
    const orbScale = 0.42 + charge * 0.68 + (hand.twoHanded ? 0.28 : 0);
    this.waterOrb.scale.setScalar(orbScale);
    this.waterOrbCore.material.opacity = 0.72 * this.fade;

    // Suspended droplets travelling along the water body
    for (let i = 0; i < this.waterDropletCount; i++) {
      const u = ((i / this.waterDropletCount) + time * 0.42) % 1;
      const idx = Math.min(n - 1, Math.floor(u * (n - 1)));
      const anchor = ptsMain[idx];
      const wobble = time * 3.0 + i * 2.1;
      this.waterDropletDummy.position.set(
        anchor.x + Math.cos(wobble) * (0.14 + (i % 3) * 0.06),
        anchor.y + Math.sin(wobble * 1.1) * (0.14 + (i % 3) * 0.05),
        anchor.z + Math.sin(wobble) * 0.12
      );
      this.waterDropletDummy.scale.setScalar((0.75 + 0.35 * Math.sin(u * Math.PI)) * this.fade);
      this.waterDropletDummy.updateMatrix();
      this.waterDroplets.setMatrixAt(i, this.waterDropletDummy.matrix);
    }
    this.waterDroplets.instanceMatrix.needsUpdate = true;
    this.waterDroplets.material.opacity = 0.85 * this.fade;
  }

  _updateFire(hand, dt, time, speedN, charge, circular) {
    // Smooth ignition & extinguishing: stationary hand stays calm and warm.
    const targetIntensity = clamp(0.28 + speedN * 0.78 + charge * 0.48 + this.castPower * 0.85, 0.22, 1.35);
    this.fireIntensity = damp(this.fireIntensity, targetIntensity, 6.2, dt);

    const dir = this.lastDir;
    // Blend natural upward buoyancy with hand movement direction!
    const thrustBlend = clamp(speedN * 0.92 + this.castPower * 0.65, 0, 0.9);
    _vA.set(0, 1, 0).lerp(dir, thrustBlend).normalize();
    _vSide.set(-_vA.y, _vA.x, 0);
    if (_vSide.lengthSq() < 1e-4) _vSide.set(1, 0, 0);
    _vSide.normalize();

    const baseLen = 1.25 + this.fireIntensity * 1.75 + (circular * 0.45);
    this.fireRibbons.forEach((ribbon, layer) => {
      const pts = ribbon.points;
      const n = pts.length;
      const spreadAngle = (layer - 2) * (0.24 + speedN * 0.08);
      const len = baseLen * (1.0 - Math.abs(layer - 2) * 0.14);
      const phase = time * (5.2 + layer * 0.9) + layer * 1.9 + this.id;
      for (let i = 0; i < n; i++) {
        const u = i / (n - 1);
        const sway = Math.sin(u * 5.2 - phase) * (0.06 + u * 0.28) * (0.55 + this.fireIntensity * 0.45);
        const buoyancy = u * u * (0.48 - thrustBlend * 0.26);
        const sOff = spreadAngle * u * len;
        pts[i].x = _vA.x * u * len + _vSide.x * (sway + sOff);
        pts[i].y = _vA.y * u * len + _vSide.y * (sway + sOff) + buoyancy;
        pts[i].z = _vA.z * u * len + Math.sin(u * 4.5 - phase * 0.8) * 0.08 * u + (layer - 2) * 0.04;
      }
      const w = (0.38 - Math.abs(layer - 2) * 0.05) * (0.85 + this.fireIntensity * 0.35);
      ribbon.update(w, PROFILE_FIRE, 0.72);
      ribbon.material.uniforms.uTime.value = time;
      ribbon.material.uniforms.uIntensity.value = this.fireIntensity;
      ribbon.material.uniforms.uOpacity.value = (layer === 2 ? 0.62 : 0.78 - Math.abs(layer - 2) * 0.08) * this.fade;
    });
  }

  _updateEarth(hand, dt, time, speedN, twoHandVel) {
    const fistScale = hand.fist ? 0.72 : hand.openPalm ? 1.24 : hand.pinching ? 0.86 : 1.0;
    const expand = clamp(1 + twoHandVel * 0.06, 0.78, 1.32);

    // Expanding horizontal ground-impact shockwave shader
    if (this.lastCastStyle === "slam" && this.castAge < 1.05) {
      const t = clamp(this.castAge / 1.05, 0, 1);
      this.earthShock.visible = true;
      this.earthShock.material.uniforms.uProgress.value = t;
      this.earthShock.material.uniforms.uColor.value.set("#e2c79a");
      this.earthShock.material.uniforms.uOpacity.value = 0.78 * this.fade;
      this.earthShock.scale.setScalar(0.85 + t * 0.85);
    } else {
      this.earthShock.visible = false;
    }

    // Heavy spring-damped motion for rock formations
    const stiffness = 18.0;
    const damping = 6.2;
    this.rocks.forEach((rock, i) => {
      const mesh = rock.mesh;
      if (rock.launched) {
        // Heavy gravity & drag
        rock.vel.y -= 4.8 * dt;
        const drag = Math.pow(0.955, dt * 60);
        rock.vel.multiplyScalar(drag);
        rock.pos.addScaledVector(rock.vel, dt);
        if (rock.pos.y < -1.85 || this.castAge > 1.75) {
          rock.launched = false;
        }
      } else {
        const a = rock.angle + time * (0.48 + speedN * 0.16) * (i % 2 ? -1 : 1) + this.spin * 0.05;
        const r = rock.radius * fistScale * expand;
        const tx = Math.cos(a) * r;
        const ty = rock.heightOffset + Math.sin(a * 0.9 + rock.phase) * 0.24 + Math.sin(time * 1.4 + rock.phase) * 0.08;
        const tz = Math.sin(a) * r * 0.55;
        const ax = ((tx - rock.pos.x) * stiffness - rock.vel.x * damping) / rock.mass;
        const ay = ((ty - rock.pos.y) * stiffness - rock.vel.y * damping) / rock.mass;
        const az = ((tz - rock.pos.z) * stiffness - rock.vel.z * damping) / rock.mass;
        rock.vel.x += ax * dt;
        rock.vel.y += ay * dt;
        rock.vel.z += az * dt;
        rock.pos.addScaledVector(rock.vel, dt);
      }
      mesh.position.copy(rock.pos);
      const rotRate = (0.35 + speedN * 0.28) / rock.mass;
      mesh.rotation.x += dt * rotRate * (i % 2 ? -1 : 1);
      mesh.rotation.y += dt * rotRate * 0.85;
      mesh.scale.setScalar(rock.size * (rock.launched ? 1.15 : 1.0) * (0.9 + speedN * 0.14));
      mesh.material.opacity = this.fade;
    });
  }

  dispose() {
    this.particles.dispose();
    this.motionTrailCore.dispose();
    this.motionTrailGroup.removeFromParent();
    this.root.traverse(obj => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose());
        else obj.material.dispose();
      }
    });
    this.root.removeFromParent();
  }
}

export class ElementalStage {
  constructor(canvas, quality = "high") {
    this.canvas = canvas;
    this.quality = quality;
    this.adaptiveScale = 1;
    this.scene = new THREE.Scene();
    this.environmentMap = createStudioEnvironment();
    this.scene.environment = this.environmentMap;
    this.scene.environmentIntensity = 0.62;
    this.sharedGlowTex = createSoftGlowTexture();

    this.camera = new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 90);
    this.camera.position.set(0, 0, 18);
    this.camera.lookAt(0, 0, 0);
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: false,
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.14;
    this.renderer.setClearColor("#05090e", 1);
    this.renderer.shadowMap.enabled = false;

    this.scene.add(new THREE.HemisphereLight("#d9efff", "#33261d", 1.55));
    const key = new THREE.DirectionalLight("#fff1d6", 2.45);
    key.position.set(-4.5, 6, 9);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight("#78ccff", 1.1);
    rim.position.set(5, -2, -4);
    this.scene.add(rim);
    const warm = new THREE.PointLight("#ff8b46", 12, 14, 2);
    warm.position.set(-5, -3, 4);
    this.scene.add(warm);

    this.videoMesh = null;
    this.videoTexture = null;
    this.effects = new Map();

    // Element-aware two-hand energy conduit
    this.pairGroup = new THREE.Group();
    this.scene.add(this.pairGroup);
    this.pairGlow = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: this.sharedGlowTex,
        color: "#8ce8ff",
        transparent: true,
        opacity: 0.55,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );
    this.pairGlow.scale.setScalar(1.8);
    this.pairGroup.add(this.pairGlow);
    this.pairBeam = new RibbonMesh(this.pairGroup, 48, createTrailMaterial(), "two-hand-conduit-core");
    this.pairBeamGlow = new RibbonMesh(this.pairGroup, 48, createTrailMaterial(), "two-hand-conduit-glow");
    this.pairGroup.visible = false;
    this.pairBlend = 0;

    this.lastHands = [];
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement || canvas);
    this.setQuality(quality);
    this.resize();
  }

  setVideo(video) {
    if (this.videoTexture) this.videoTexture.dispose();
    if (this.videoMesh) {
      this.scene.remove(this.videoMesh);
      this.videoMesh.geometry.dispose();
      this.videoMesh.material.dispose();
    }
    this.video = video;
    this.videoTexture = new THREE.VideoTexture(video);
    this.videoTexture.colorSpace = THREE.SRGBColorSpace;
    this.videoTexture.minFilter = THREE.LinearFilter;
    this.videoTexture.magFilter = THREE.LinearFilter;
    this.videoMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(24, 13.5),
      new THREE.MeshBasicMaterial({ map: this.videoTexture, toneMapped: false })
    );
    this.videoMesh.scale.x = -1;
    this.videoMesh.position.set(0, 0, -4.8);
    this.scene.add(this.videoMesh);
    this.resize();
  }

  mapImageToWorld(imagePoint, depth = 0.35) {
    const screenPoint = imageToViewport(imagePoint, this.videoCrop || {
      x: 0, y: 0, width: 1, height: 1
    }, true);
    const world = viewportToWorld(screenPoint, depth, {
      z: this.camera.position.z,
      near: this.camera.near,
      aspect: this.camera.aspect,
      fovRadians: THREE.MathUtils.degToRad(this.camera.fov)
    });
    return new THREE.Vector3(world.x, world.y, world.z);
  }

  setQuality(quality) {
    this.quality = quality;
    this._applyPixelRatio();
  }

  setAdaptiveScale(scale) {
    const next = clamp(scale, 0.68, 1);
    if (Math.abs(next - this.adaptiveScale) < 0.025) return;
    this.adaptiveScale = next;
    this._applyPixelRatio();
  }

  _applyPixelRatio() {
    const base = this.quality === "high" ? 1.7 : this.quality === "medium" ? 1.35 : 1;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, base * this.adaptiveScale));
    this.resize();
  }

  getDiagnostics() {
    const info = this.renderer.info;
    return {
      drawCalls: info.render.calls,
      triangles: info.render.triangles,
      geometries: info.memory.geometries,
      textures: info.memory.textures,
      pixelRatio: this.renderer.getPixelRatio(),
      adaptiveScale: this.adaptiveScale
    };
  }

  resize() {
    const host = this.canvas.parentElement || this.canvas;
    const width = Math.max(1, host.clientWidth);
    const height = Math.max(1, host.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    const tangent = Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5));
    const visibleHeight = 2 * this.camera.position.z * tangent;
    const visibleWidth = visibleHeight * this.camera.aspect;
    if (this.videoMesh) {
      const videoHeight = 2 * (this.camera.position.z - this.videoMesh.position.z) * tangent;
      const videoWidth = videoHeight * this.camera.aspect;
      this.videoMesh.scale.set(-videoWidth / 24, videoHeight / 13.5, 1);
      this.videoCrop = coverCrop(
        (this.video.videoWidth || 16) / (this.video.videoHeight || 9),
        this.camera.aspect
      );
      this.videoTexture.repeat.set(this.videoCrop.width, this.videoCrop.height);
      this.videoTexture.offset.set(this.videoCrop.x, this.videoCrop.y);
    }
    this.worldWidth = visibleWidth;
    this.worldHeight = visibleHeight;
  }

  update(hands, element, dt, time) {
    const safeDt = clamp(dt, 0.001, 0.05);
    const seen = new Set();
    hands.forEach(hand => { hand.twoHanded = hands.length >= 2; });

    if (hands.length >= 2) {
      const a = hands[0].position, b = hands[1].position;
      _vMid.addVectors(a, b).multiplyScalar(0.5);
      const distance = a.distanceTo(b);
      this.pairGroup.visible = true;
      this.pairBlend = damp(this.pairBlend, 1, 8.5, safeDt);
      this.pairGroup.position.copy(_vMid);
      const pal = PALETTES[element] || PALETTES.air;
      this.pairGlow.material.color.set(pal[1]);
      this.pairGlow.scale.setScalar((1.4 + Math.sin(time * 3.8) * 0.14) * clamp(1.25 - distance * 0.1, 0.65, 1.35));
      this.pairGlow.material.opacity = 0.42 * this.pairBlend;

      _vStart.subVectors(a, _vMid);
      _vEnd.subVectors(b, _vMid);
      const n = this.pairBeam.points.length;
      for (let i = 0; i < n; i++) {
        const u = i / (n - 1);
        const env = Math.sin(Math.PI * u);
        const wave = Math.sin(u * TAU * 2.0 - time * 3.4) * 0.16 * env;
        const bx = _vStart.x + (_vEnd.x - _vStart.x) * u;
        const by = _vStart.y + (_vEnd.y - _vStart.y) * u + wave;
        const bz = _vStart.z + (_vEnd.z - _vStart.z) * u + Math.cos(u * TAU * 1.5 - time * 2.6) * 0.22 * env;
        this.pairBeam.points[i].x = bx;
        this.pairBeam.points[i].y = by;
        this.pairBeam.points[i].z = bz;
        this.pairBeamGlow.points[i].x = bx;
        this.pairBeamGlow.points[i].y = by;
        this.pairBeamGlow.points[i].z = bz - 0.04;
      }
      const pairEnergy = clamp(1.2 - distance * 0.16, 0.35, 1.0);
      this.pairBeamGlow.update(0.28 * pairEnergy, PROFILE_AIR, 0.72);
      this.pairBeam.update(0.11 * pairEnergy, PROFILE_AIR, 0.72);
      this.pairBeam.material.uniforms.uColorCore.value.set(pal[2]);
      this.pairBeam.material.uniforms.uColorOuter.value.set(pal[1]);
      this.pairBeam.material.uniforms.uTime.value = time;
      this.pairBeam.material.uniforms.uOpacity.value = 0.85 * this.pairBlend;
      this.pairBeamGlow.material.uniforms.uColorCore.value.set(pal[1]);
      this.pairBeamGlow.material.uniforms.uColorOuter.value.set(pal[3]);
      this.pairBeamGlow.material.uniforms.uTime.value = time * 0.8;
      this.pairBeamGlow.material.uniforms.uOpacity.value = 0.45 * this.pairBlend;
    } else {
      this.pairBlend = damp(this.pairBlend, 0, 7.5, safeDt);
      this.pairGroup.visible = this.pairBlend > 0.02;
      this.pairGlow.material.opacity = 0.42 * this.pairBlend;
    }

    for (const hand of hands) {
      seen.add(hand.id);
      let effect = this.effects.get(hand.id);
      if (!effect) {
        effect = new HandEffect(this.scene, hand.id, this.quality, this.sharedGlowTex);
        this.effects.set(hand.id, effect);
      }
      effect.update(hand, element, safeDt, time);
    }

    for (const [id, effect] of this.effects) {
      if (!seen.has(id)) {
        const age = time - effect.lastSeen;
        effect.fadeOut(safeDt, time);
        if (age > 1.8) {
          effect.dispose();
          this.effects.delete(id);
        }
      }
    }
    this.lastHands = hands;
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }

  clear() {
    this.effects.forEach(effect => effect.dispose());
    this.effects.clear();
    this.pairGroup.visible = false;
    this.pairBlend = 0;
  }

  dispose() {
    this.clear();
    this.resizeObserver.disconnect();
    this.pairBeam.dispose();
    this.pairBeamGlow.dispose();
    this.pairGlow.material.dispose();
    this.sharedGlowTex.dispose();
    if (this.videoTexture) this.videoTexture.dispose();
    if (this.videoMesh) {
      this.videoMesh.geometry.dispose();
      this.videoMesh.material.dispose();
    }
    this.renderer.dispose();
    this.environmentMap.dispose();
  }
}
