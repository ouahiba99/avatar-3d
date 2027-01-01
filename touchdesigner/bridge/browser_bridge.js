export class TouchDesignerBridge {
  constructor({ url = "ws://127.0.0.1:8765", onStatus = () => {} } = {}) {
    this.url = url;
    this.onStatus = onStatus;
    this.socket = null;
    this.lastSentAt = 0;
    this.enabled = false;
  }

  connect() {
    if (this.socket && (this.socket.readyState === WebSocket.OPEN || this.socket.readyState === WebSocket.CONNECTING)) return;
    this.enabled = true;
    this.onStatus("CONNECTING");
    try {
      this.socket = new WebSocket(this.url);
      this.socket.addEventListener("open", () => this.onStatus("CONNECTED"));
      this.socket.addEventListener("close", () => this.onStatus("DISCONNECTED"));
      this.socket.addEventListener("error", () => this.onStatus("CONNECTION ERROR"));
    } catch (error) {
      this.onStatus("UNAVAILABLE");
    }
  }

  clear() {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      try { this.socket.send(JSON.stringify({ type: "fire", active: false, intensity: 0, hand: null })); } catch (_) {}
    }
  }

  disconnect() {
    this.enabled = false;
    if (this.socket) {
      try {
        if (this.socket.readyState === WebSocket.OPEN) {
          this.socket.send(JSON.stringify({ type: "fire", active: false, intensity: 0 }));
        }
        this.socket.close();
      } catch (_) {}
    }
    this.socket = null;
    this.onStatus("DISCONNECTED");
  }

  send(hands, element, timestamp) {
    if (!this.enabled || !this.socket || this.socket.readyState !== WebSocket.OPEN) return;
    if (timestamp - this.lastSentAt < 33) return;
    this.lastSentAt = timestamp;
    const hand = hands?.[0];
    const fireSelected = element === "fire";
    const speed = hand?.velocity?.length?.() || 0;
    const charge = Math.max(0, Math.min(1, hand?.charge || 0));
    const cast = hand?.castEvent ? Math.max(0, Math.min(1, hand.castStrength || 0.5)) : 0;
    const intensity = fireSelected && hand
      ? Math.max(0, Math.min(1, 0.12 + speed * 0.095 + charge * 0.48 + cast * 0.65))
      : 0;
    const packet = {
      type: "fire",
      active: Boolean(fireSelected && hand && (intensity > 0.08)),
      element,
      timestamp,
      intensity,
      hand: hand ? {
        x: Math.max(0, Math.min(1, hand.rawCenter?.x ?? 0.5)),
        y: Math.max(0, Math.min(1, hand.rawCenter?.y ?? 0.5)),
        worldX: hand.position?.x || 0,
        worldY: hand.position?.y || 0,
        worldZ: hand.position?.z || 0,
        vx: hand.velocity?.x || 0,
        vy: hand.velocity?.y || 0,
        vz: hand.velocity?.z || 0,
        speed,
        charge,
        cast,
        pinch: Boolean(hand.pinching),
        fist: Boolean(hand.fist),
        openPalm: Boolean(hand.openPalm),
        gesture: hand.moveName || hand.gesture || "FLOW"
      } : null
    };
    try { this.socket.send(JSON.stringify(packet)); } catch (_) {}
  }
}
