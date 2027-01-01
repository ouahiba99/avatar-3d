import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.188.0/build/three.module.js";
import { coverCrop, imageToViewport, viewportToWorld, predictPosition } from "./motion_core.mjs";

const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const damp = (a, b, lambda, dt) => THREE.MathUtils.damp(a, b, lambda, dt);
const smoothstep = (a, b, v) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const angleDelta = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));
const PALETTES = {
  air: ["#d7f3ff", "#7bcfff", "#ffffff", "#4e99d6"],
  water: ["#37c8e8", "#8af0ff", "#e3ffff", "#1686b9"],
  fire: ["#ff5637", "#ff9b38", "#fff2a3", "#bf321e"],
  earth: ["#a47d53", "#d0ad7d", "#ead6ad", "#627b55"]
};
const asColor = value => new THREE.Color(value);
const tmpObject = new THREE.Object3D();
const tmpColor = new THREE.Color();

function createStudioEnvironment() {
  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 512;
  const ctx = canvas.getContext("2d");
  const base = ctx.createLinearGradient(0, 0, 0, 512);
  base.addColorStop(0, "#607888");
  base.addColorStop(0.24, "#273f4d");
  base.addColorStop(0.58, "#182832");
  base.addColorStop(1, "#090f15");
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 1024, 512);
  const panels = [
    [115, 66, 155, 92], [386, 28, 92, 154],
    [710, 54, 168, 106], [926, 238, 58, 132]
  ];
  for (const [x, y, w, h] of panels) {
    const halo = ctx.createRadialGradient(x + w * 0.5, y + h * 0.5, 2, x + w * 0.5, y + h * 0.5, Math.max(w, h) * 1.2);
    halo.addColorStop(0, "rgba(220,246,255,0.48)");
    halo.addColorStop(1, "rgba(120,190,220,0)");
    ctx.fillStyle = halo;
    ctx.fillRect(x - w, y - h, w * 3, h * 3);
    ctx.fillStyle = "rgba(238,249,255,0.92)";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "rgba(255,255,255,0.98)";
    ctx.fillRect(x + w * 0.08, y + h * 0.06, w * 0.84, h * 0.09);
  }
  ctx.fillStyle = "rgba(90,165,195,0.12)";
  ctx.fillRect(0, 325, 1024, 4);
  const texture = new THREE.CanvasTexture(canvas);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}


class ParticleField {
  constructor(parent, capacity = 210) {
    this.capacity = capacity;
    this.cursor = 0;
    this.items = Array.from({ length: capacity }, () => ({
      position: new THREE.Vector3(0, -1000, 0),
      velocity: new THREE.Vector3(),
      life: 0,
      maxLife: 1,
      size: 0.1,
      rotation: new THREE.Vector3(),
      spin: new THREE.Vector3(),
      color: new THREE.Color("#ffffff"),
      gravity: 0.0,
      drag: 0.985
    }));
    this.geometry = new THREE.IcosahedronGeometry(1, 1);
    this.material = new THREE.MeshStandardMaterial({
      color: "#ffffff",
      emissive: "#000000",
      emissiveIntensity: 0,
      roughness: 0.42,
      metalness: 0.02,
      transparent: true,
      opacity: 0.92,
      depthWrite: false
    });
    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, capacity);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    this.mesh.count = capacity;
    parent.add(this.mesh);
    this.palette = PALETTES.air.map(asColor);
  }

  setElement(element) {
    this.palette = PALETTES[element].map(asColor);
  }

  emit(count, origin, direction, options = {}) {
    const spread = options.spread ?? 0.48;
    const speed = options.speed ?? 1.5;
    const life = options.life ?? 0.72;
    const gravity = options.gravity ?? 0;
    const drag = options.drag ?? 0.986;
    const depthSpread = options.depthSpread ?? 0.45;
    const palette = options.palette || this.palette;
    const side = new THREE.Vector3(-direction.y, direction.x, 0.15).normalize();
    for (let n = 0; n < count; n++) {
      const item = this.items[this.cursor];
      this.cursor = (this.cursor + 1) % this.capacity;
      const s = (Math.random() - 0.5) * 2;
      const t = (Math.random() - 0.5) * 2;
      item.position.copy(origin).addScaledVector(side, s * spread)
        .add(new THREE.Vector3((Math.random() - 0.5) * spread,
          (Math.random() - 0.5) * spread, (Math.random() - 0.5) * depthSpread));
      item.velocity.copy(direction).multiplyScalar(speed * (0.38 + Math.random() * 0.95));
      item.velocity.addScaledVector(side, s * speed * 0.82);
      item.velocity.z += t * speed * 0.34;
      item.velocity.y += options.lift ?? 0;
      item.life = life * (0.72 + Math.random() * 0.72);
      item.maxLife = item.life;
      item.size = 0.055 + Math.random() * 0.12;
      item.rotation.set(Math.random() * TAU, Math.random() * TAU, Math.random() * TAU);
      item.spin.set((Math.random() - 0.5) * 2.8, (Math.random() - 0.5) * 2.8, (Math.random() - 0.5) * 2.8);
      item.color.copy(palette[Math.floor(Math.random() * palette.length)]);
      item.gravity = gravity;
      item.drag = drag;
    }
  }

  update(dt, time) {
    for (let i = 0; i < this.capacity; i++) {
      const p = this.items[i];
      if (p.life > 0) {
        p.life -= dt;
        const fade = clamp(p.life / p.maxLife, 0, 1);
        p.velocity.y += p.gravity * dt;
        p.velocity.multiplyScalar(Math.pow(p.drag, dt * 60));
        p.position.addScaledVector(p.velocity, dt);
        p.position.z += Math.sin(time * 2.1 + i * 1.71) * dt * 0.035;
        p.rotation.addScaledVector(p.spin, dt);
        tmpObject.position.copy(p.position);
        tmpObject.rotation.set(p.rotation.x, p.rotation.y, p.rotation.z);
        tmpObject.scale.setScalar(p.size * (0.15 + fade * 0.85));
        tmpObject.updateMatrix();
        this.mesh.setMatrixAt(i, tmpObject.matrix);
        tmpColor.copy(p.color).multiplyScalar(0.4 + fade * 0.6);
        this.mesh.setColorAt(i, tmpColor);
      } else {
        tmpObject.position.set(0, -1000, 0);
        tmpObject.scale.setScalar(0);
        tmpObject.rotation.set(0, 0, 0);
        tmpObject.updateMatrix();
        this.mesh.setMatrixAt(i, tmpObject.matrix);
        tmpColor.setRGB(0, 0, 0);
        this.mesh.setColorAt(i, tmpColor);
      }
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  clear() {
    this.items.forEach(p => { p.life = 0; });
  }

  dispose() {
    this.geometry.dispose();
    this.material.dispose();
  }
}

function createRibbon(parent, segments, material, name) {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array((segments + 1) * 2 * 3);
  const uvs = new Float32Array((segments + 1) * 2 * 2);
  const indices = [];
  for (let i = 0; i <= segments; i++) {
    const u = i / segments;
    uvs[i * 4] = u;
    uvs[i * 4 + 1] = 0;
    uvs[i * 4 + 2] = u;
    uvs[i * 4 + 3] = 1;
    if (i < segments) {
      const a = i * 2;
      indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
  }
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = name;
  mesh.frustumCulled = false;
  parent.add(mesh);
  mesh.userData.segments = segments;
  return mesh;
}

function updateRibbon(mesh, points, width, phase = 0, taperPower = 0.8) {
  const segments = mesh.userData.segments;
  const position = mesh.geometry.getAttribute("position");
  const array = position.array;
  const cameraDirection = new THREE.Vector3(0, 0, 1);
  for (let i = 0; i <= segments; i++) {
    const p = points[Math.min(i, points.length - 1)];
    const before = points[Math.max(0, i - 1)];
    const after = points[Math.min(points.length - 1, i + 1)];
    const tangent = after.clone().sub(before).normalize();
    let side = tangent.clone().cross(cameraDirection);
    if (side.lengthSq() < 0.0001) side.set(-tangent.y, tangent.x, 0);
    side.normalize();
    const u = i / segments;
    const taper = Math.pow(Math.max(0.02, Math.sin(Math.PI * (0.04 + u * 0.96))), taperPower);
    const half = width * taper * (0.68 + 0.32 * Math.sin(u * Math.PI));
    const wave = Math.sin(u * 18 + phase) * 0.012;
    const left = p.clone().addScaledVector(side, half).add(new THREE.Vector3(0, 0, wave));
    const right = p.clone().addScaledVector(side, -half).add(new THREE.Vector3(0, 0, -wave));
    const k = i * 6;
    array[k] = left.x; array[k + 1] = left.y; array[k + 2] = left.z;
    array[k + 3] = right.x; array[k + 4] = right.y; array[k + 5] = right.z;
  }
  position.needsUpdate = true;
  mesh.geometry.computeVertexNormals();
  mesh.geometry.computeBoundingSphere();
}

function makeRock(seed, color) {
  let state = seed >>> 0;
  const random = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const geometry = new THREE.DodecahedronGeometry(0.25 + random() * 0.1, 0);
  const pos = geometry.getAttribute("position");
  for (let i = 0; i < pos.count; i++) {
    const scale = 0.78 + random() * 0.42;
    pos.setXYZ(i, pos.getX(i) * scale, pos.getY(i) * scale, pos.getZ(i) * scale);
  }
  geometry.computeVertexNormals();
  const material = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.88,
    metalness: 0.08,
    flatShading: true
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}

function makeElementGroup(parent, element) {
  const group = new THREE.Group();
  group.name = element + "-bending";
  parent.add(group);
  return group;
}

class HandEffect {
  constructor(scene, id, quality) {
    this.id = id;
    this.root = new THREE.Group();
    this.root.name = "hand-effect-" + id;
    scene.add(this.root);
    this.element = null;
    this.quality = quality;
    this.lastCast = -10;
    this.lastSeen = 0;
    this.castAge = 10;
    this.spin = 0;
    this.energy = 0;
    this.bodyInfluence = 0;
    this.castPower = 0;
    this.lastCastStyle = "release";
    this.previousElement = null;
    this.elementTransitionAge = 1;
    this.displayAngle = 0;
    this.recoil = 0;

    this.core = new THREE.Mesh(
      new THREE.SphereGeometry(0.13, 24, 18),
      new THREE.MeshPhysicalMaterial({
        color: "#effbff",
        emissive: "#54bce8",
        emissiveIntensity: 1.25,
        roughness: 0.18,
        metalness: 0.06,
        clearcoat: 1,
        clearcoatRoughness: 0.12,
        transparent: true,
        opacity: 0.84,
        depthWrite: false
      })
    );
    this.root.add(this.core);
    this.coreHalo = new THREE.Mesh(
      new THREE.TorusGeometry(0.32, 0.012, 10, 80),
      new THREE.MeshBasicMaterial({ color: "#c4f3ff", transparent: true, opacity: 0.62 })
    );
    this.root.add(this.coreHalo);

    this.particles = new ParticleField(this.root, quality === "high" ? 280 : quality === "low" ? 100 : 190);

    this.groups = {};
    this.groups.air = makeElementGroup(this.root, "air");
    this.groups.water = makeElementGroup(this.root, "water");
    this.groups.fire = makeElementGroup(this.root, "fire");
    this.groups.earth = makeElementGroup(this.root, "earth");

    this._buildAir();
    this._buildWater();
    this._buildFire();
    this._buildEarth();
    this.shock = new THREE.Mesh(
      new THREE.TorusGeometry(0.7, 0.026, 10, 96),
      new THREE.MeshBasicMaterial({ color: "#e8faff", transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    this.shock.rotation.x = 0.08;
    this.root.add(this.shock);
    this.shock.visible = false;

    // A persistent, world-space ribbon turns the actual wrist path into the
    // elemental "form" instead of keeping every effect trapped at the palm.
    this.motionTrailGroup = new THREE.Group();
    this.motionTrailGroup.name = "motion-trail-" + id;
    scene.add(this.motionTrailGroup);
    this.motionTrailCore = createRibbon(
      this.motionTrailGroup,
      64,
      new THREE.MeshBasicMaterial({
        color: "#e9fbff", transparent: true, opacity: 0,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false
      }),
      "bending-path-core"
    );
    this.motionTrailGlow = createRibbon(
      this.motionTrailGroup,
      64,
      new THREE.MeshBasicMaterial({
        color: "#70cfff", transparent: true, opacity: 0,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false
      }),
      "bending-path-glow"
    );
    this.motionTrailCore.visible = false;
    this.motionTrailGlow.visible = false;
    this.setElement("air");
  }

  _buildAir() {
    const g = this.groups.air;
    this.airRings = [];
    const ringColors = ["#bfefff", "#78cfff", "#e7fbff"];
    for (let i = 0; i < 4; i++) {
      const material = new THREE.MeshBasicMaterial({
        color: ringColors[i % ringColors.length],
        transparent: true,
        opacity: 0.28 + (i % 2) * 0.12,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      });
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.58 + i * 0.14, 0.018 + (i % 2) * 0.01, 10, 96), material);
      ring.scale.set(1.18, 0.78, 1);
      ring.rotation.set(i * 0.82, i * 0.46, i * 1.25);
      ring.position.z = (i - 1.5) * 0.12;
      g.add(ring);
      this.airRings.push(ring);
    }
    this.airRibbons = [
      createRibbon(g, 72, new THREE.MeshBasicMaterial({ color: "#b9edff", transparent: true, opacity: 0.64, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }), "air-stream-a"),
      createRibbon(g, 72, new THREE.MeshBasicMaterial({ color: "#63b9ef", transparent: true, opacity: 0.38, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }), "air-stream-b")
    ];
    this.airAfterglow = new THREE.Mesh(
      new THREE.SphereGeometry(0.52, 22, 18),
      new THREE.MeshBasicMaterial({ color: "#83d9ff", transparent: true, opacity: 0.055, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    g.add(this.airAfterglow);
  }

  _buildWater() {
    const g = this.groups.water;
    this.waterRibbon = createRibbon(g, 112,
      new THREE.MeshPhysicalMaterial({
        color: "#43cde8",
        emissive: "#087e9d",
        emissiveIntensity: 0.42,
        roughness: 0.12,
        metalness: 0.12,
        clearcoat: 1,
        clearcoatRoughness: 0.04,
        transparent: true,
        opacity: 0.84,
        side: THREE.DoubleSide,
        depthWrite: false
      }), "water-current");
    this.waterHighlight = createRibbon(g, 112,
      new THREE.MeshBasicMaterial({ color: "#e4ffff", transparent: true, opacity: 0.7, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }), "water-specular-ribbon");
    this.waterOrb = new THREE.Group();
    g.add(this.waterOrb);
    this.waterOrbCore = new THREE.Mesh(
      new THREE.SphereGeometry(0.26, 32, 24),
      new THREE.MeshPhysicalMaterial({
        color: "#b4f8ff",
        emissive: "#168da8",
        emissiveIntensity: 0.48,
        roughness: 0.045,
        metalness: 0.02,
        clearcoat: 1,
        clearcoatRoughness: 0.025,
        transparent: true,
        opacity: 0.8
      })
    );
    this.waterOrb.add(this.waterOrbCore);
    this.waterOrbShell = new THREE.Mesh(
      new THREE.SphereGeometry(0.35, 24, 18),
      new THREE.MeshBasicMaterial({ color: "#80eaff", transparent: true, opacity: 0.13, side: THREE.BackSide, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    this.waterOrb.add(this.waterOrbShell);
    this.waterOrbit = new THREE.Mesh(
      new THREE.TorusGeometry(0.48, 0.012, 10, 80),
      new THREE.MeshBasicMaterial({ color: "#b9f8ff", transparent: true, opacity: 0.62, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    this.waterOrb.add(this.waterOrbit);
    this.waterDroplets = Array.from({ length: 5 }, (_, i) => {
      const droplet = new THREE.Mesh(
        new THREE.SphereGeometry(0.055 + (i % 2) * 0.018, 14, 10),
        new THREE.MeshPhysicalMaterial({
          color: i % 2 ? "#d7ffff" : "#63d8ef",
          emissive: "#168da8",
          emissiveIntensity: 0.22,
          roughness: 0.035,
          metalness: 0.02,
          clearcoat: 1,
          transparent: true,
          opacity: 0.88
        })
      );
      this.waterOrb.add(droplet);
      return droplet;
    });
  }

  _buildFire() {
    const g = this.groups.fire;
    this.fireRibbons = [
      createRibbon(g, 88, new THREE.MeshBasicMaterial({ color: "#b72b1f", transparent: true, opacity: 0.5, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }), "fire-outer-tongue"),
      createRibbon(g, 88, new THREE.MeshBasicMaterial({ color: "#ff6a2d", transparent: true, opacity: 0.72, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }), "fire-middle-tongue"),
      createRibbon(g, 88, new THREE.MeshBasicMaterial({ color: "#fff1a2", transparent: true, opacity: 0.86, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }), "fire-hot-core")
    ];
    this.fireCoil = new THREE.Mesh(
      new THREE.TorusGeometry(0.28, 0.035, 10, 64),
      new THREE.MeshBasicMaterial({ color: "#ff8b32", transparent: true, opacity: 0.68, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    g.add(this.fireCoil);
  }

  _buildEarth() {
    const g = this.groups.earth;
    this.rocks = [];
    for (let i = 0; i < 9; i++) {
      const palette = ["#8c6848", "#b28b5e", "#66513f", "#c0a17a", "#6f8060"];
      const mesh = makeRock(1907 + i * 53 + this.id * 97, palette[i % palette.length]);
      g.add(mesh);
      const edge = new THREE.LineSegments(
        new THREE.EdgesGeometry(mesh.geometry, 24),
        new THREE.LineBasicMaterial({ color: "#d6bd91", transparent: true, opacity: 0.12 })
      );
      mesh.add(edge);
      this.rocks.push({
        mesh,
        angle: i * TAU / 9,
        radius: 0.8 + (i % 4) * 0.18,
        size: 0.68 + (i % 3) * 0.2,
        velocity: new THREE.Vector3(),
        position: new THREE.Vector3(),
        launched: false,
        phase: i * 1.73
      });
    }
    this.earthCore = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.18, 1),
      new THREE.MeshStandardMaterial({ color: "#a9c38b", roughness: 0.62, metalness: 0.12, emissive: "#334f29", emissiveIntensity: 0.5, flatShading: true })
    );
    g.add(this.earthCore);
    this.earthPulse = new THREE.Mesh(
      new THREE.TorusGeometry(0.46, 0.026, 10, 96),
      new THREE.MeshBasicMaterial({
        color: "#d8c39b", transparent: true, opacity: 0,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false
      })
    );
    this.earthPulse.rotation.x = Math.PI * 0.5;
    this.earthPulse.position.y = -0.78;
    this.earthPulse.visible = false;
    g.add(this.earthPulse);
  }

  setElement(element) {
    if (!PALETTES[element] || element === this.element) return;
    this.previousElement = this.element;
    this.element = element;
    this.elementTransitionAge = 0;
    Object.entries(this.groups).forEach(([name, group]) => {
      group.visible = name === element || name === this.previousElement;
      if (name === element) group.scale.setScalar(0.78);
    });
    this.particles.setElement(element);
    this.core.material.color.set(PALETTES[element][2]);
    this.core.material.emissive.set(PALETTES[element][1]);
    this.coreHalo.material.color.set(PALETTES[element][0]);
    this.motionTrailCore.material.color.set(PALETTES[element][2]);
    this.motionTrailGlow.material.color.set(PALETTES[element][1]);
  }

  update(hand, element, dt, time) {
    this.setElement(element);
    this.root.visible = true;
    this.motionTrailGroup.visible = true;
    this.lastSeen = time;
    const p = hand.position;
    const predicted = predictPosition(
      [p.x, p.y, p.z],
      [hand.velocity?.x || 0, hand.velocity?.y || 0, hand.velocity?.z || 0],
      0.022,
      0.16
    );
    this.root.position.set(predicted[0], predicted[1], predicted[2]);
    const speed = hand.speed || 0;
    const speedN = clamp(speed / 5.5, 0, 1);
    const velocityAngle = speed > 0.55
      ? Math.atan2(hand.velocity.y, hand.velocity.x)
      : (hand.angle || 0);
    const targetAngle = (hand.angle || 0) + angleDelta(hand.angle || 0, velocityAngle) * speedN * 0.24;
    this.displayAngle += angleDelta(this.displayAngle, targetAngle) * (1 - Math.exp(-dt * (5.5 + speedN * 4)));
    this.root.rotation.z = this.displayAngle;
    const acceleration = hand.acceleration || { x: 0, y: 0 };
    this.root.rotation.x = damp(this.root.rotation.x, clamp((hand.normal?.x || 0) * 0.34 + acceleration.y * 0.018, -0.48, 0.48), 6.5, dt);
    this.root.rotation.y = damp(this.root.rotation.y, clamp((hand.normal?.y || 0) * 0.3 - acceleration.x * 0.018, -0.42, 0.42), 6.5, dt);
    this._updateElementTransition(dt);
    const charge = hand.charge || 0;
    const armExtension = clamp(hand.armExtension || 0, 0, 1);
    const torsoLean = clamp(hand.torsoLean || 0, -1, 1);
    const stance = clamp(hand.stance || 0, 0, 1);
    const bodyDrive = clamp(hand.bodyDrive || 0, 0, 1);
    this.bodyInfluence = damp(this.bodyInfluence, bodyDrive, 4.2, dt);
    this.energy = damp(this.energy, Math.max(speedN * 0.52, charge, bodyDrive * 0.26, hand.castEvent ? 1 : 0), 5.5, dt);
    this.castPower = damp(this.castPower, 0, 2.7, dt);
    const bodyScale = 1 + armExtension * 0.12 + stance * 0.055;
    this.recoil = damp(this.recoil, 0, 8.5, dt);
    const dynamicScale = bodyScale * (1 - this.recoil * 0.13 + this.energy * 0.035);
    this.root.scale.setScalar(damp(this.root.scale.x || 1, dynamicScale, 7.2, dt));
    this.spin += (hand.angularVelocity || 0) * dt;
    this.castAge += dt;
    this.core.scale.setScalar(0.72 + charge * 0.74 + this.energy * 0.22 + Math.sin(time * 4.2 + this.id) * 0.035);
    this.core.material.opacity = 0.46 + this.energy * 0.36;
    this.coreHalo.rotation.z += dt * (1.2 + speedN * 3.4);
    this.coreHalo.scale.setScalar(0.86 + charge * 0.45 + Math.sin(time * 3.1) * 0.06);

    if (hand.castEvent) {
      this.recoil = 1;
      this.lastCast = time;
      this.castAge = 0;
      this.lastCastStyle = hand.castStyle || "release";
      this.castPower = Math.max(this.castPower, hand.castStrength || charge || 0.35);
      this.shock.visible = true;
      this.shock.scale.setScalar(0.26 + (hand.castStrength || 0) * 0.24);
      this.particles.emit(element === "earth" ? 42 : 30, new THREE.Vector3(), hand.direction, {
        speed: 2.1 + (hand.castStrength || 0) * 3.2,
        spread: 0.42,
        depthSpread: 0.8,
        life: 0.86,
        gravity: element === "fire" ? 0.4 : element === "earth" ? -1.8 : -0.12,
        lift: element === "fire" ? 1.1 : 0
      });
      if (element === "earth") {
        this.rocks.forEach((rock, i) => {
          rock.launched = true;
          if (this.lastCastStyle === "slam") {
            rock.position.y = -0.72;
            rock.velocity.set(
              hand.direction.x * 0.42,
              2.7 + (i % 4) * 0.34 + (hand.castStrength || 0) * 0.65,
              hand.direction.z * 0.36
            );
          } else {
            rock.velocity.copy(hand.direction).multiplyScalar(2.0 + (i % 3) * 0.46);
            rock.velocity.y += 1.1 + (i % 4) * 0.16;
            rock.velocity.z += 0.28 + (i % 2) * 0.16;
          }
        });
      }
    }

    if (this.castAge < 0.8) {
      const t = this.castAge / 0.8;
      this.shock.visible = true;
      this.shock.scale.setScalar(0.28 + t * 3.2);
      this.shock.material.opacity = (1 - t) * 0.58;
      this.shock.material.color.set(PALETTES[element][1]);
    } else {
      this.shock.visible = false;
    }

    const moveDir = hand.direction || new THREE.Vector3(0, 1, 0);
    if (speed > 0.35 && !hand.castEvent) {
      const count = element === "fire" ? 4 : element === "water" ? 3 : 2;
      this.particles.emit(count, new THREE.Vector3(0, 0, 0), moveDir, {
        speed: 0.35 + speedN * 1.2,
        spread: element === "air" ? 0.42 : 0.24,
        depthSpread: 0.42,
        life: element === "fire" ? 0.58 : 0.76,
        gravity: element === "fire" ? 0.38 : element === "earth" ? -1.3 : 0
      });
    }

    this._updateMotionTrail(hand, element, speedN, charge, time);
    if (element === "air") this._updateAir(hand, dt, time, speedN, bodyDrive, torsoLean);
    if (element === "water") this._updateWater(hand, dt, time, speedN, charge, armExtension);
    if (element === "fire") this._updateFire(hand, dt, time, speedN, charge, bodyDrive, armExtension);
    if (element === "earth") this._updateEarth(hand, dt, time, speedN, stance, torsoLean);
    this.particles.update(dt, time);
  }

  _updateMotionTrail(hand, element, speedN, charge, time) {
    const samples = (hand.motionTrail || []).slice(-40);
    const active = samples.length >= 3 &&
      (speedN > 0.018 || charge > 0.035 || this.castAge < 0.68);
    if (!active) {
      this.motionTrailCore.visible = false;
      this.motionTrailGlow.visible = false;
      return;
    }

    // Keep the trail in world space: it records the bender's actual gesture,
    // then gives each element its own physical language.
    const curve = new THREE.CatmullRomCurve3(samples);
    const points = curve.getPoints(64);
    const tangent = new THREE.Vector3();
    const side = new THREE.Vector3();
    const normal = new THREE.Vector3(0, 0, 1);
    const total = points.length - 1;
    const turn = hand.circularDirection || 1;
    for (let i = 0; i < points.length; i++) {
      const u = i / total;
      const p = points[i];
      const before = points[Math.max(0, i - 1)];
      const after = points[Math.min(total, i + 1)];
      tangent.subVectors(after, before).normalize();
      side.crossVectors(normal, tangent).normalize();
      if (side.lengthSq() < 0.001) side.set(-tangent.y, tangent.x, 0);
      const envelope = Math.sin(Math.PI * u);
      if (element === "air") {
        const orbit = (u * 3.2 + time * 0.22) * TAU * turn;
        p.addScaledVector(side, Math.sin(orbit) * (0.035 + speedN * 0.065) * envelope);
        p.z += Math.cos(orbit) * 0.055 * envelope;
      } else if (element === "water") {
        const wave = Math.sin(u * TAU * 2.4 - time * 1.8) * (0.045 + charge * 0.035);
        p.addScaledVector(side, wave * envelope);
        p.z += Math.sin(u * TAU * 1.6 - time * 1.25) * 0.07 * envelope;
      } else if (element === "fire") {
        const flicker = Math.sin(u * 41 - time * 13 + this.id) * 0.018;
        p.addScaledVector(side, flicker * envelope);
        p.z += Math.sin(u * 28 - time * 10) * 0.035 * envelope;
      } else if (element === "earth") {
        const grit = Math.sin(u * 15 + this.id) * 0.018 * envelope;
        p.addScaledVector(side, grit);
        p.z += Math.sin(u * 9 + this.id) * 0.018 * envelope;
      }
    }

    const baseWidth = 0.048 + speedN * 0.085 + charge * 0.06 + this.castPower * 0.045;
    const elementWidth = element === "water" ? 1.7 : element === "air" ? 1.35 : element === "earth" ? 0.9 : 1.2;
    const width = baseWidth * elementWidth;
    const glowWidth = element === "air" ? 3.1 : element === "water" ? 2.8 : 2.5;
    updateRibbon(this.motionTrailGlow, points, width * glowWidth, time * (element === "fire" ? 4.2 : 1.4), 0.54);
    updateRibbon(this.motionTrailCore, points, width, time * (element === "water" ? 2.5 : 1.8), 0.62);
    const alpha = clamp(0.26 + speedN * 0.52 + charge * 0.26 +
      (this.castAge < 0.52 ? 0.2 : 0), 0, 1);
    this.motionTrailCore.material.opacity = alpha * (element === "earth" ? 0.9 : 1);
    this.motionTrailGlow.material.opacity = alpha * (element === "fire" ? 0.62 : 0.56);
    this.motionTrailCore.visible = true;
    this.motionTrailGlow.visible = true;
  }

  _updateElementTransition(dt) {
    this.elementTransitionAge = Math.min(0.34, this.elementTransitionAge + dt);
    const t = smoothstep(0, 0.34, this.elementTransitionAge);
    Object.entries(this.groups).forEach(([name, group]) => {
      if (name === this.element) {
        group.visible = true;
        group.scale.setScalar(0.78 + 0.22 * t);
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

  _updateAir(hand, dt, time, speedN, bodyDrive = 0, torsoLean = 0) {
    const g = this.groups.air;
    const turn = hand.angularVelocity || 0;
    const rotationSense = hand.circularDirection || 1;
    const circular = hand.circularStrength || 0;
    this.airRings.forEach((ring, i) => {
      const sign = i % 2 ? -1 : 1;
      ring.rotation.x += dt * (0.65 + i * 0.27) * sign;
      ring.rotation.y = damp(ring.rotation.y, torsoLean * 0.42, 2.6, dt);
      ring.rotation.y += dt * (0.48 + speedN * 1.45 + bodyDrive * 0.35) * (i % 3 ? 1 : -1);
      ring.rotation.z += dt * (0.82 + Math.abs(turn) * 0.2) * sign * rotationSense;
      const pulse = 1 + Math.sin(time * 2.6 + i * 1.3) * 0.045 + speedN * 0.12 + circular * 0.16 + this.castPower * 0.12;
      ring.scale.set(1.18 * pulse, 0.78 * pulse, 1);
      ring.material.opacity = 0.2 + speedN * 0.2 + (hand.openPalm ? 0.12 : 0);
    });
    const pathsA = [], pathsB = [];
    const direction = (hand.direction || new THREE.Vector3(0, 1, 0)).clone().normalize();
    const side = new THREE.Vector3(-direction.y, direction.x, 0).normalize();
    const phase = time * (1.05 + speedN * 1.6 + circular * 0.7) * rotationSense + this.spin * 0.28;
    const gust = hand.openPalm && (hand.velocity?.y || 0) > 0.22;
    for (let i = 0; i <= 72; i++) {
      const u = i / 72;
      if (circular > 0.24) {
        // Circular palm redirection: a broad, expanding vortex around the hand.
        const a = -1.25 + u * TAU * (1.7 + circular * 0.75) + phase;
        const r = 0.24 + u * (1.15 + speedN * 0.52 + circular * 0.42 + this.castPower * 0.34);
        pathsA.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r * 0.82, Math.sin(a * 1.6) * 0.28));
        const b = a + Math.PI * 0.82;
        pathsB.push(new THREE.Vector3(Math.cos(b) * r * 0.86, Math.sin(b) * r * 0.82, Math.cos(a * 1.25) * 0.34));
      } else {
        // Upward gust sweep: wind follows the palm vector and lifts at its tip.
        const reach = 1.25 + speedN * 1.7 + bodyDrive * 0.55 + this.castPower * 0.55;
        const envelope = Math.sin(Math.PI * u);
        const curl = Math.sin(u * TAU * 0.72 + phase * 0.18) * (0.28 + speedN * 0.18);
        const p = new THREE.Vector3()
          .addScaledVector(direction, u * reach)
          .addScaledVector(side, curl)
          .add(new THREE.Vector3(0, envelope * (gust ? 0.95 : 0.52), 0));
        p.z = Math.sin(u * TAU * 1.15 + phase) * 0.12;
        pathsA.push(p);
        const p2 = p.clone().addScaledVector(side, 0.16 + Math.sin(u * TAU) * 0.12);
        p2.y += Math.sin(u * Math.PI) * 0.16;
        p2.z -= 0.13;
        pathsB.push(p2);
      }
    }
    updateRibbon(this.airRibbons[0], pathsA, 0.085 + speedN * 0.055, phase);
    updateRibbon(this.airRibbons[1], pathsB, 0.058 + speedN * 0.04, -phase, 0.9);
    this.airAfterglow.scale.setScalar(0.74 + speedN * 0.2 + Math.sin(time * 3) * 0.05);
    this.airAfterglow.material.opacity = 0.035 + speedN * 0.065;
    if (Math.abs(hand.angularVelocity || 0) > 0.75) {
      this.particles.emit(2, new THREE.Vector3(), hand.direction, {
        speed: 0.5, spread: 0.6, depthSpread: 0.4, life: 0.95, gravity: 0
      });
    }
  }

  _updateWater(hand, dt, time, speedN, charge, armExtension = 0) {
    // Water follows the bender's actual palm direction. Circular forms pull a
    // vortex inward; straight sweeps redirect a broad, rising wave.
    const turn = hand.circularDirection || 1;
    const circular = clamp(hand.circularStrength || 0, 0, 1);
    const direction = (hand.direction || new THREE.Vector3(0, 1, 0)).clone().normalize();
    const side = new THREE.Vector3(-direction.y, direction.x, 0).normalize();
    const phase = time * (1.25 + speedN * 1.4 + circular * 1.1) * turn + this.spin * 0.16;
    const points = [], highlight = [];
    const spiralMode = circular > 0.28;
    const reach = 1.35 + speedN * 1.5 + charge * 0.85 + armExtension * 0.48 + this.castPower * 0.8;
    for (let i = 0; i <= 112; i++) {
      const u = i / 112;
      let p;
      if (spiralMode) {
        // Top-down spiral pull: a wide, expanding coil that follows the
        // detected direction and the user's clockwise/counter-clockwise turn.
        const a = phase + u * TAU * (1.55 + circular * 1.15);
        const radius = 0.12 + u * (0.48 + circular * 0.95 + charge * 0.32);
        p = new THREE.Vector3()
          .addScaledVector(direction, Math.cos(a) * radius)
          .addScaledVector(side, Math.sin(a) * radius * 0.9);
        p.z = Math.sin(a * 1.25 - time * 1.7) * (0.06 + u * 0.2);
      } else {
        // Side-profile wave redirect: an S-shaped stream that travels away
        // from the palm, arches upward, then curls back like a breaking wave.
        const envelope = Math.sin(Math.PI * u);
        const forward = u * reach;
        const lateral = Math.sin(u * Math.PI * 1.15 + phase * 0.16) * (0.18 + speedN * 0.22);
        const lift = envelope * (0.48 + speedN * 0.5 + charge * 0.3);
        const curlBack = Math.pow(u, 2.2) * Math.sin(u * TAU * 0.78 + phase * 0.2) * (0.22 + charge * 0.22);
        p = new THREE.Vector3()
          .addScaledVector(direction, forward - curlBack)
          .addScaledVector(side, lateral)
          .add(new THREE.Vector3(0, lift, 0));
        p.z = Math.sin(u * TAU * 1.2 - time * 1.8) * (0.045 + u * 0.12);
      }
      points.push(p);
      const shimmer = new THREE.Vector3(
        p.x * 0.985 + direction.x * 0.012,
        p.y * 0.985 + direction.y * 0.012,
        p.z + 0.075 + Math.sin(u * TAU * 2 - time * 3) * 0.018
      );
      highlight.push(shimmer);
    }
    const width = (spiralMode ? 0.19 : 0.24) + speedN * 0.12 + charge * 0.09 + this.castPower * 0.07;
    updateRibbon(this.waterRibbon, points, width, phase, 0.42);
    updateRibbon(this.waterHighlight, highlight, 0.045 + speedN * 0.018, phase + 0.8, 0.48);

    // Open, raised palms create a mist lift; a held pinch gathers a compact orb.
    const mistLift = hand.openPalm && hand.velocity?.y > 0.18;
    this.waterOrb.visible = charge > 0.06 || hand.twoHanded;
    const orbScale = 0.38 + charge * 0.72 + (hand.twoHanded ? 0.32 : 0);
    this.waterOrb.scale.setScalar(orbScale);
    this.waterOrb.rotation.set(time * 0.4, time * 0.7, time * 0.85);
    this.waterOrb.position.set(0, 0, 0.15);
    this.waterOrbit.rotation.x = 0.65 + Math.sin(time * 0.7) * 0.2;
    this.waterOrbit.rotation.y = time * 1.5;
    this.waterDroplets.forEach((droplet, i) => {
      const orbit = time * (1.05 + i * 0.075) + i * TAU / this.waterDroplets.length;
      const radius = 0.43 + 0.08 * Math.sin(time * 2.2 + i * 1.7);
      droplet.position.set(
        Math.cos(orbit) * radius,
        Math.sin(orbit * 1.12) * radius * 0.78,
        0.12 + Math.sin(orbit * 1.8) * 0.16
      );
      droplet.scale.setScalar(0.72 + charge * 0.42 + speedN * 0.2);
    });
    if (mistLift) {
      this.particles.emit(2, new THREE.Vector3(0, 0.12, 0), new THREE.Vector3(0, 1, 0), {
        speed: 0.42 + speedN * 0.35, spread: 0.22, depthSpread: 0.12,
        life: 0.72, gravity: -0.28, lift: 0.85,
        palette: [asColor("#d9ffff"), asColor("#79dff4"), asColor("#ffffff")]
      });
    }
    this.waterRibbon.material.opacity = 0.76 + speedN * 0.16 + charge * 0.08;
    this.waterHighlight.material.opacity = 0.82;
  }

  _updateFire(hand, dt, time, speedN, charge, bodyDrive = 0, armExtension = 0) {
    const direction = hand.direction || new THREE.Vector3(0, 1, 0);
    const side = new THREE.Vector3(-direction.y, direction.x, 0.18).normalize();
    const length = 0.85 + speedN * 1.45 + charge * 0.72 + (hand.circularStrength || 0) * 0.32 + bodyDrive * 0.5 + armExtension * 0.22 + this.castPower * 1.25;
    this.fireRibbons.forEach((ribbon, layer) => {
      const points = [];
      const phase = time * (5.8 + layer * 1.2) + this.id * 1.7 + layer * 2.1;
      for (let i = 0; i <= 88; i++) {
        const u = i / 88;
        const flicker = Math.sin(u * 17 + phase) * (0.025 + u * 0.13);
        const split = Math.sin(u * 9 - phase * 0.44) * (0.04 + u * 0.12);
        const p = new THREE.Vector3()
          .addScaledVector(direction, u * length)
          .addScaledVector(side, flicker + split * (layer - 1) * 0.45);
        p.z += Math.sin(u * 12 + phase) * (0.035 + u * 0.12) + layer * 0.035;
        points.push(p);
      }
      updateRibbon(ribbon, points, [0.28, 0.18, 0.075][layer] * (0.88 + charge * 0.38), phase, layer === 0 ? 0.42 : 0.72);
      ribbon.material.opacity = [0.34, 0.58, 0.76][layer] * (0.86 + speedN * 0.28);
    });
    this.fireCoil.rotation.x += dt * (1.8 + speedN * 3);
    this.fireCoil.rotation.y += dt * 2.4;
    this.fireCoil.scale.setScalar(0.78 + charge * 0.42 + Math.sin(time * 8) * 0.05);
    this.fireCoil.material.opacity = 0.48 + charge * 0.28;
  }

  _updateEarth(hand, dt, time, speedN, stance = 0, torsoLean = 0) {
    const fistScale = hand.fist ? 0.68 : hand.openPalm ? 1.2 : hand.pinching ? 0.82 : 1;
    const grounded = 1 + stance * 0.26;
    const leanOffset = torsoLean * 0.2;
    this.earthCore.rotation.set(time * 0.4, time * 0.8, time * 0.6);
    if (this.lastCastStyle === "slam" && this.castAge < 0.92) {
      const t = clamp(this.castAge / 0.92, 0, 1);
      this.earthPulse.visible = true;
      this.earthPulse.scale.setScalar(0.18 + t * 3.25);
      this.earthPulse.material.opacity = (1 - t) * 0.62;
    } else {
      this.earthPulse.visible = false;
    }
    this.earthCore.scale.setScalar(0.8 + speedN * 0.24 + (hand.fist ? 0.18 : 0));
    this.rocks.forEach((rock, i) => {
      const mesh = rock.mesh;
      if (rock.launched) {
        rock.velocity.y -= 3.6 * dt;
        rock.velocity.multiplyScalar(Math.pow(0.965, dt * 60));
        rock.position.addScaledVector(rock.velocity, dt);
        if (rock.position.y < -1.75 || this.castAge > 1.5) {
          rock.launched = false;
          rock.position.multiplyScalar(0.2);
          rock.velocity.multiplyScalar(0.1);
        }
      } else {
        const angle = rock.angle + time * (0.72 + speedN * 0.22 + (hand.circularStrength || 0) * 0.38) * (i % 2 ? -1 : 1) + this.spin * 0.08;
        const target = new THREE.Vector3(
          Math.cos(angle) * rock.radius * fistScale * grounded + leanOffset,
          (Math.sin(angle) * rock.radius * 0.7 * fistScale + Math.sin(time * 2 + rock.phase) * 0.12) * (1 - stance * 0.12),
          Math.sin(angle * 1.6 + rock.phase) * 0.5
        );
        rock.position.lerp(target, 1 - Math.exp(-dt * (5.2 + speedN * 1.5)));
      }
      mesh.position.copy(rock.position);
      mesh.rotation.x += dt * (0.8 + i * 0.035) * (i % 2 ? -1 : 1) * (1 + stance * 0.22);
      mesh.rotation.y += dt * (0.72 + speedN * 0.4);
      mesh.rotation.z += dt * (0.42 + i * 0.04);
      mesh.scale.setScalar(rock.size * (rock.launched ? 1.12 : 1) * (0.88 + speedN * 0.18));
    });
  }

  dispose() {
    this.particles.dispose();
    this.motionTrailGroup.removeFromParent();
    this.motionTrailCore.geometry.dispose();
    this.motionTrailCore.material.dispose();
    this.motionTrailGlow.geometry.dispose();
    this.motionTrailGlow.material.dispose();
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
    this.scene = new THREE.Scene();
    this.environmentMap = createStudioEnvironment();
    this.scene.environment = this.environmentMap;
    this.scene.environmentIntensity = 0.58;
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
    this.renderer.toneMappingExposure = 1.18;
    this.renderer.setClearColor("#05090e", 1);
    this.renderer.shadowMap.enabled = false;

    this.scene.add(new THREE.HemisphereLight("#d9efff", "#30251d", 1.45));
    const key = new THREE.DirectionalLight("#fff2d8", 2.15);
    key.position.set(-4.5, 6, 9);
    this.scene.add(key);
    const fill = new THREE.PointLight("#58c9ff", 24, 18, 2);
    fill.position.set(4, 2.5, 5);
    this.scene.add(fill);
    const warm = new THREE.PointLight("#ff8b46", 12, 14, 2);
    warm.position.set(-5, -3, 4);
    this.scene.add(warm);

    this.videoMesh = null;
    this.videoTexture = null;
    this.effects = new Map();
    this.pairGroup = new THREE.Group();
    this.scene.add(this.pairGroup);
    this.pairOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.27, 32, 24),
      new THREE.MeshPhysicalMaterial({
        color: "#bdf6ff",
        emissive: "#42cae9",
        emissiveIntensity: 1.25,
        roughness: 0.08,
        metalness: 0.04,
        clearcoat: 1,
        transparent: true,
        opacity: 0.82
      })
    );
    this.pairGroup.add(this.pairOrb);
    this.pairShell = new THREE.Mesh(
      new THREE.SphereGeometry(0.43, 24, 18),
      new THREE.MeshBasicMaterial({ color: "#7ce7ff", transparent: true, opacity: 0.16, side: THREE.BackSide, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    this.pairGroup.add(this.pairShell);
    this.pairRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.62, 0.018, 10, 96),
      new THREE.MeshBasicMaterial({ color: "#d8fbff", transparent: true, opacity: 0.66, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    this.pairGroup.add(this.pairRing);
    this.pairBeam = createRibbon(
      this.pairGroup, 64,
      new THREE.MeshBasicMaterial({
        color: "#8feaff", transparent: true, opacity: 0.7,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false
      }),
      "two-hand-energy-current"
    );
    this.pairBeamGlow = createRibbon(
      this.pairGroup, 64,
      new THREE.MeshBasicMaterial({
        color: "#c8f7ff", transparent: true, opacity: 0.22,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false
      }),
      "two-hand-energy-halo"
    );
    this.pairGroup.visible = false;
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
    const ratio = quality === "high" ? 1.7 : quality === "medium" ? 1.35 : 1;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, ratio));
    this.resize();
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
    const seen = new Set();
    hands.forEach(hand => { hand.twoHanded = hands.length >= 2; });
    if (hands.length >= 2) {
      const a = hands[0].position, b = hands[1].position;
      const midpoint = a.clone().add(b).multiplyScalar(0.5);
      const distance = a.distanceTo(b);
      this.pairGroup.visible = true;
      this.pairBlend = damp(this.pairBlend || 0, 1, 8.5, dt);
      this.pairGroup.position.copy(midpoint);
      this.pairGroup.scale.setScalar(clamp(1.25 - distance * 0.12, 0.55, 1.18) * this.pairBlend);
      this.pairRing.rotation.x = Math.sin(time * 0.8) * 0.55;
      this.pairRing.rotation.y = time * 1.35;
      this.pairOrb.scale.setScalar(0.85 + Math.sin(time * 3.8) * 0.12);
      const start = a.clone().sub(midpoint);
      const end = b.clone().sub(midpoint);
      const bow = new THREE.Vector3(0, 0, 0.28 + Math.sin(time * 3.2) * 0.08);
      const conduitCurve = new THREE.CatmullRomCurve3([
        start,
        start.clone().lerp(bow, 0.38),
        bow,
        end.clone().lerp(bow, 0.38),
        end
      ]);
      const conduit = conduitCurve.getPoints(64);
      const pairEnergy = clamp(1.15 - distance * 0.18, 0.28, 1);
      updateRibbon(this.pairBeamGlow, conduit, 0.12 + pairEnergy * 0.08, time * 1.6, 0.56);
      updateRibbon(this.pairBeam, conduit, 0.045 + pairEnergy * 0.035, -time * 2.1, 0.65);
      this.pairBeam.material.opacity = 0.44 + pairEnergy * 0.3;
      this.pairBeamGlow.material.opacity = 0.12 + pairEnergy * 0.2;
    } else {
      this.pairBlend = damp(this.pairBlend || 0, 0, 9, dt);
      this.pairGroup.visible = this.pairBlend > 0.015;
      this.pairGroup.scale.setScalar(Math.max(0.001, this.pairBlend));
    }
    for (const hand of hands) {
      seen.add(hand.id);
      let effect = this.effects.get(hand.id);
      if (!effect) {
        effect = new HandEffect(this.scene, hand.id, this.quality);
        this.effects.set(hand.id, effect);
      }
      effect.update(hand, element, dt, time);
    }
    for (const [id, effect] of this.effects) {
      if (!seen.has(id)) {
        const age = time - effect.lastSeen;
        effect.particles.update(dt, time);
        if (age > 0.18) {
          effect.root.visible = false;
          effect.motionTrailGroup.visible = false;
        }
        if (age > 2.2) {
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
  }

  dispose() {
    this.clear();
    this.resizeObserver.disconnect();
    if (this.videoTexture) this.videoTexture.dispose();
    if (this.videoMesh) {
      this.videoMesh.geometry.dispose();
      this.videoMesh.material.dispose();
    }
    this.renderer.dispose();
    this.environmentMap.dispose();
  }
}
