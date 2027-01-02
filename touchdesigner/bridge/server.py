#!/usr/bin/env python3
"""Local browser -> OSC bridge for Avatar 3D / TouchDesigner.

Binds only to loopback. Browser connects to ws://127.0.0.1:8765;
TouchDesigner receives OSC on 127.0.0.1:7001.
"""
import asyncio
import json
import math
import signal
from pythonosc.udp_client import SimpleUDPClient
from websockets.asyncio.server import serve

HOST = "127.0.0.1"
WS_PORT = 8765
OSC_HOST = "127.0.0.1"
OSC_PORT = 7001
osc = SimpleUDPClient(OSC_HOST, OSC_PORT)

def number(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default

def send_state(packet):
    hand = packet.get("hand") or {}
    values = {
        "active": 1.0 if packet.get("active") else 0.0,
        "intensity": max(0.0, min(1.0, number(packet.get("intensity")))),
        "x": max(0.0, min(1.0, number(hand.get("x"), 0.5))),
        "y": max(0.0, min(1.0, number(hand.get("y"), 0.5))),
        "world_x": number(hand.get("worldX")),
        "world_y": number(hand.get("worldY")),
        "world_z": number(hand.get("worldZ")),
        "vx": number(hand.get("vx")),
        "vy": number(hand.get("vy")),
        "vz": number(hand.get("vz")),
        "speed": number(hand.get("speed")),
        "charge": max(0.0, min(1.0, number(hand.get("charge")))),
        "cast": max(0.0, min(1.0, number(hand.get("cast")))),
        "pinch": 1.0 if hand.get("pinch") else 0.0,
        "fist": 1.0 if hand.get("fist") else 0.0,
        "open_palm": 1.0 if hand.get("openPalm") else 0.0,
    }
    for name, value in values.items():
        osc.send_message(f"/avatar/fire/{name}", value)

async def handler(websocket):
    print(f"[connected] browser {websocket.remote_address}")
    try:
        async for raw in websocket:
            if len(raw) > 16_384:
                continue
            try:
                packet = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue

            if packet.get("type") == "fire":
                hand = packet.get("hand") or {}
                print(
                    f"[fire] active={packet.get('active')} "
                    f"intensity={packet.get('intensity')} "
                    f"x={hand.get('x')} y={hand.get('y')} "
                    f"charge={hand.get('charge')} cast={hand.get('cast')}",
                    flush=True
                )
                send_state(packet)

    except Exception as exc:
        print(f"[connection ended] {exc}")
    finally:
        send_state({"active": False, "intensity": 0, "hand": None})
        print("[disconnected] fire output reset")
        
async def main():
    print(f"Avatar 3D TouchDesigner bridge")
    print(f"WebSocket: ws://{HOST}:{WS_PORT}")
    print(f"OSC target: {OSC_HOST}:{OSC_PORT}")
    print("Press Ctrl+C to stop.")
    async with serve(handler, HOST, WS_PORT, max_size=16_384, ping_interval=20):
        await asyncio.Future()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBridge stopped.")
