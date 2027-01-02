#!/usr/bin/env python3
"""Static validation for the TouchDesigner cinematic GPU fire engine."""
from __future__ import annotations

import ast
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "touchdesigner" / "project" / "build_fire_engine_gpu.py"


def extract_shader(source: str) -> str:
    tree = ast.parse(source, filename=str(SOURCE))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Attribute)
            and target.attr == "text"
            and isinstance(target.value, ast.Name)
            and target.value.id == "shader"
            for target in node.targets
        ):
            continue
        value = node.value
        if isinstance(value, ast.Call) and value.args:
            literal = value.args[0]
            if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                return textwrap.dedent(literal.value)
    raise AssertionError("Could not find embedded fire_shader GLSL source")


def main() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    compile(source, str(SOURCE), "exec")
    shader = extract_shader(source)

    contracts = (
        'create("glslTOP","fire_render")',
        'osc = comp.create("oscinCHOP", "oscin1")',
        'create("nullTOP","fire_out")',
        'osc.par.port = 7001',
        'glsl.par.pixeldat=shader.path',
        'bind(3,"uMotion"',
    )
    missing = [item for item in contracts if item not in source]
    if missing:
        raise AssertionError("Missing TouchDesigner contract(s): " + ", ".join(missing))

    features = (
        "uniform float uTime;", "uniform vec4 uHand;",
        "uniform vec4 uGesture;", "uniform vec4 uMotion;",
        "TDOutputSwizzle", "fbm(", "float flame(",
        "shield", "orb", "lance", "spiral", "smoke", "spark", "core",
    )
    missing = [item for item in features if item not in shader]
    if missing:
        raise AssertionError("Missing shader feature(s): " + ", ".join(missing))

    for left, right in (("{", "}"), ("(", ")")):
        if shader.count(left) != shader.count(right):
            raise AssertionError(f"Unbalanced GLSL delimiters: {left}{right}")

    print("PASS: GPU builder Python syntax")
    print("PASS: embedded GLSL uniforms and shader contracts")
    print("PASS: flame, hot core, shield, orb, cast lance, spiral, smoke and sparks")
    print("PASS: OSC 7001 and transparent fire_out contract")
    print("NOTE: actual Vulkan shader compilation and live visual checks require TouchDesigner")


if __name__ == "__main__":
    main()
