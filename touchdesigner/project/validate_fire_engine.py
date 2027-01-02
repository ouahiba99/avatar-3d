#!/usr/bin/env python3
"""Static validation for the embedded TouchDesigner Script TOP callback.

This validates Python syntax and expected renderer contracts without requiring
TouchDesigner to be installed on the CI runner.
"""
from __future__ import annotations

import ast
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "touchdesigner" / "project" / "build_fire_engine.py"


def extract_callback(source: str) -> str:
    tree = ast.parse(source, filename=str(SOURCE))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Attribute)
            and target.attr == "text"
            and isinstance(target.value, ast.Name)
            and target.value.id == "callbacks"
            for target in node.targets
        ):
            continue
        value = node.value
        if isinstance(value, ast.Call) and value.args:
            literal = value.args[0]
            if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                return textwrap.dedent(literal.value)
    raise AssertionError("Could not find callbacks.text embedded Script TOP source")


def main() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    compile(source, str(SOURCE), "exec")
    callback = extract_callback(source)
    compile(callback, f"{SOURCE}::fire_callbacks", "exec")

    required = (
        "def onCook(scriptOp):",
        "def _read(chop, name, default=0.0):",
        "def _draw_embers(",
        "copyNumpyArray(rgba)",
        "oscinCHOP",
        "scriptTOP",
        "nullTOP",
        'osc.par.port = 7001',
    )
    missing = [token for token in required if token not in source and token not in callback]
    if missing:
        raise AssertionError("Missing renderer contract(s): " + ", ".join(missing))

    for feature in ("tongues", "smoke", "core", "embers", "charge", "cast", "open_palm", "pinch", "punch", "shield", "orb", "spiral", "orbit_energy", "cast_envelope", "gesture_phase"):
        if feature not in callback.lower():
            raise AssertionError(f"Expected cinematic feature missing: {feature}")

    print("PASS: bootstrap Python syntax")
    print("PASS: embedded Script TOP callback syntax")
    print("PASS: OSC 7001 / Script TOP / fire_out contract")
    print("PASS: flame, hot core, smoke, embers, charge, cast and gesture-specific firebending forms")


if __name__ == "__main__":
    main()
