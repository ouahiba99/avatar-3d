#!/usr/bin/env python3
"""Validate the TouchDesigner GPU fire bootstrap and compile its pixel shader."""
from __future__ import annotations

import ast
import shutil
import subprocess
import tempfile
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


def compile_glsl(shader: str) -> None:
    compiler = shutil.which("glslangValidator")
    if not compiler:
        raise RuntimeError("glslangValidator is required; install the glslang-tools package")

    # TouchDesigner injects these declarations into GLSL TOP pixel shaders.
    td_preamble = """#version 460
in vec3 vUV;
struct TDTexInfo { vec4 res; };
uniform TDTexInfo uTDOutputInfo;
vec4 TDOutputSwizzle(vec4 color) { return color; }
"""
    with tempfile.NamedTemporaryFile("w", suffix=".frag", encoding="utf-8") as shader_file:
        shader_file.write(td_preamble)
        shader_file.write(shader)
        shader_file.flush()
        result = subprocess.run(
            [compiler, "-S", "frag", shader_file.name],
            check=False,
            capture_output=True,
            text=True,
        )
    if result.returncode:
        raise AssertionError("GLSL compiler failed:\n" + result.stdout + result.stderr)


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
        'channel = "avatar/fire/{}".format(name)',
    )
    missing = [item for item in contracts if item not in source]
    if missing:
        raise AssertionError("Missing TouchDesigner contract(s): " + ", ".join(missing))

    features = (
        "uniform float uTime;", "uniform vec4 uHand;",
        "uniform vec4 uGesture;", "uniform vec4 uMotion;",
        "TDOutputSwizzle", "fbm(", "float flame(",
        "vec4 firePixel = vec4(clamp(color, 0.0, 1.0) * alpha, alpha);",
        "shield", "orb", "lance", "spiral", "smoke", "spark", "core",
    )
    missing = [item for item in features if item not in shader]
    if missing:
        raise AssertionError("Missing shader feature(s): " + ", ".join(missing))

    # These are reserved in GLSL/ESSL implementations; use semantic names instead.
    for reserved in ("active", "cast", "filter", "input", "output", "common", "sample"):
        import re
        if re.search(r"\b" + reserved + r"\b", shader):
            raise AssertionError(f"Reserved GLSL identifier used: {reserved}")

    for left, right in (("{", "}"), ("(", ")")):
        if shader.count(left) != shader.count(right):
            raise AssertionError(f"Unbalanced GLSL delimiters: {left}{right}")

    compile_glsl(shader)

    print("PASS: GPU builder Python syntax")
    print("PASS: TouchDesigner uniforms and OSC 7001 / fire_out contracts")
    print("PASS: slash-delimited OSC channel bindings and premultiplied RGBA output")
    print("PASS: cinematic flame, hot core, shield, orb, cast lance, spiral, smoke and embers")
    print("PASS: reserved GLSL identifier check")
    print("PASS: GLSL 4.60 pixel shader compilation (TouchDesigner built-ins stubbed)")
    print("NOTE: live Vulkan/TouchDesigner shader binding and visual checks still require TouchDesigner")


if __name__ == "__main__":
    main()
