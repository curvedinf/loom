#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 goldens for the gfx908 decode-tail kernels."""

import importlib.util
from pathlib import Path
import math
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def silu(value):
    return value * sigmoid(value)


GDP_HEAD = """kernel.decl @llm.mistral5.gdp.output(%tokens: index, %heads: index) launch(%rows: index, %groups: index, %vd: index, %epsilon: f32, %count: buffer, %input: buffer, %gate: buffer, %norm: buffer, %output: buffer)
kernel.decl @llm.mistral5.gdp.decay(%tokens_grid: index, %heads_grid: index) launch(%tokens: index, %heads: index, %baked_decay: i1, %count: buffer, %decays: buffer, %a: buffer, %bias: buffer, %output: buffer)
"""


def gdp_file(prep):
    parts = [GDP_HEAD]
    tokens, heads, vd = 3, 2, 64
    epsilon = 1e-5
    count = [2, 0, 0]
    inp, gate, norm = [], [], []
    for row in range(tokens):
        for head in range(heads):
            for i in range(vd):
                inp.append(f32(((row * 13 + head * 7 + i * 5) % 29 - 14) / 16.0))
                gate.append(f32(((row * 5 + head * 11 + i * 3) % 23 - 11) / 8.0))
    for head in range(heads):
        for i in range(vd):
            norm.append(f32(0.75 + ((head * 3 + i) % 7) / 16.0))
    expected = [0.0] * (tokens * heads * vd)
    for row in range(2):
        for head in range(heads):
            base = (row * heads + head) * vd
            weighted = [inp[base + i] * silu(gate[base + i]) for i in range(vd)]
            rms = math.sqrt(math.fsum(v * v for v in weighted) / vd + epsilon)
            for i in range(vd):
                expected[base + i] = f32(weighted[i] / rms * norm[head * vd + i])
    command = f"""  %tokens = index.constant {tokens} : index
  %heads = index.constant {heads} : index
  %vd = index.constant {vd} : index
  %epsilon = scalar.constant {epsilon} : f32
  kernel.launch @llm.mistral5.gdp.output[%tokens, %heads](%tokens, %heads, %vd, %epsilon, %count, %input, %gate, %norm, %output) : [index, index](index, index, index, f32, buffer, buffer, buffer, buffer, buffer)
"""
    parts.append(
        prep.scenario(
            "gfx908.tail_gdp_output",
            [
                ("count", "i32", 3, -99),
                ("input", "f32", len(inp), -777.0),
                ("gate", "f32", len(gate), -777.0),
                ("norm", "f32", len(norm), -777.0),
                ("output", "f32", len(expected), -777.0),
            ],
            {
                "count": prep.bytes_of(count, "i"),
                "input": prep.bytes_of(inp, "f"),
                "gate": prep.bytes_of(gate, "f"),
                "norm": prep.bytes_of(norm, "f"),
            },
            {"output": prep.bytes_of(expected, "f")},
            command,
            approximate=("output",),
            tolerances={"output": (2e-5, 2e-5)},
        )
    )
    # Decay with baked coefficients and one inactive row left untouched.
    tokens, heads = 2, 3
    count = [1, 0, 0]
    decays = [
        f32(((r * 7 + h * 5) % 17 - 8) / 8.0)
        for r in range(tokens)
        for h in range(heads)
    ]
    base = [f32(-0.5 + h / 8.0) for h in range(heads)]
    bias = [f32(-0.25 + h / 4.0) for h in range(heads)]
    expected = [-777.0] * (tokens * heads)
    for h in range(heads):
        biased = decays[h] + bias[h]
        magnitude = abs(biased)
        exponent = math.exp(-magnitude)
        tail = exponent - 0.5 * exponent * exponent
        rounded = math.log(1.0 + exponent)
        log = tail if exponent < 0.000244140625 else rounded
        linear = biased if biased >= 0.0 else 0.0
        positive = linear + log
        retain = math.exp(base[h] * positive)
        expected[h] = f32(retain)
    command = """  %tokens = index.constant 2 : index
  %heads = index.constant 3 : index
  %baked = scalar.constant true : i1
  kernel.launch @llm.mistral5.gdp.decay[%tokens, %heads](%tokens, %heads, %baked, %count, %decays, %a, %bias, %output) : [index, index](index, index, i1, buffer, buffer, buffer, buffer, buffer)
"""
    parts.append(
        prep.scenario(
            "gfx908.tail_gdp_decay",
            [
                ("count", "i32", 3, -99),
                ("decays", "f32", len(decays), -777.0),
                ("a", "f32", len(base), -777.0),
                ("bias", "f32", len(bias), -777.0),
                ("output", "f32", len(expected), -777.0),
            ],
            {
                "count": prep.bytes_of(count, "i"),
                "decays": prep.bytes_of(decays, "f"),
                "a": prep.bytes_of(base, "f"),
                "bias": prep.bytes_of(bias, "f"),
            },
            {"output": prep.bytes_of(expected, "f")},
            command,
            approximate=("output",),
            tolerances={"output": (2e-5, 2e-5)},
        )
    )
    return "".join(parts)


WIDE_HEAD = """template.decl @llm.mistral5.wide_residual_read2(%rows: index, %width: index, %baked_read: i1, %epsilon: f32, %count: buffer, %read_weights0: buffer, %read_weights1: buffer, %gamma0: buffer, %gamma1: buffer, %state: buffer, %output0: buffer, %output1: buffer)
"""


def wide_case(prep, name, rows, width, count_value, baked):
    epsilon = 1e-5
    count = [count_value, 0, 0]
    read0 = [-0.5, 0.25, 1.0]
    read1 = [0.75, -0.25, 0.5]
    if not baked:
        read0 = [-1.25, 0.5, -0.25]
        read1 = [0.125, 1.5, -0.75]
    gamma0 = [f32(1.0 + (c % 5 - 2) / 16.0) for c in range(width)]
    gamma1 = [f32(0.75 + (c % 7 - 3) / 32.0) for c in range(width)]
    state = []
    for r in range(rows):
        for s in range(3):
            for c in range(width):
                state.append(f32(((r * 11 + s * 7 + c * 5) % 31 - 15) / 16.0))
    active = max(0, min(count_value, rows))

    def coeff(values, stream):
        return values[stream] if baked else f32(sigmoid(values[stream]))

    r0 = [coeff(read0, s) for s in range(3)]
    r1 = [coeff(read1, s) for s in range(3)]
    out0 = [0.0] * (rows * width)
    out1 = [0.0] * (rows * width)
    for r in range(rows):
        if r >= active:
            continue
        sums = [[0.0, 0.0] for _ in range(2)]
        cols = [[], []]
        for c in range(width):
            v = [state[(r * 3 + s) * width + c] for s in range(3)]
            c0 = (r0[0] * v[0] + r0[1] * v[1]) + r0[2] * v[2]
            c1 = (r1[0] * v[0] + r1[1] * v[1]) + r1[2] * v[2]
            cols[0].append(c0)
            cols[1].append(c1)
            sums[0][0] += c0 * c0
            sums[0][1] += c1 * c1
        inv0 = 1.0 / math.sqrt(sums[0][0] / width + epsilon)
        inv1 = 1.0 / math.sqrt(sums[0][1] / width + epsilon)
        for c in range(width):
            out0[r * width + c] = f32(cols[0][c] * inv0 * gamma0[c])
            out1[r * width + c] = f32(cols[1][c] * inv1 * gamma1[c])
    buffers = [
        ("count", "i32", 3, -99),
        ("read0", "f32", 3, -777.0),
        ("read1", "f32", 3, -777.0),
        ("gamma0", "f32", width, -777.0),
        ("gamma1", "f32", width, -777.0),
        ("state", "f32", rows * 3 * width, -777.0),
        ("output0", "f32", rows * width, -777.0),
        ("output1", "f32", rows * width, -777.0),
    ]
    command = f"""  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  %baked = scalar.constant {str(baked).lower()} : i1
  %epsilon = scalar.constant {epsilon} : f32
  template.apply<@llm.mistral5.wide_residual_read2>(%rows, %width, %baked, %epsilon, %count, %read0, %read1, %gamma0, %gamma1, %state, %output0, %output1) : (index, index, i1, f32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
"""
    return prep.scenario(
        name,
        buffers,
        {
            "count": prep.bytes_of(count, "i"),
            "read0": prep.bytes_of(read0, "f"),
            "read1": prep.bytes_of(read1, "f"),
            "gamma0": prep.bytes_of(gamma0, "f"),
            "gamma1": prep.bytes_of(gamma1, "f"),
            "state": prep.bytes_of(state, "f"),
        },
        {
            "output0": prep.bytes_of(out0, "f"),
            "output1": prep.bytes_of(out1, "f"),
        },
        command,
        approximate=("output0", "output1"),
        tolerances={"output0": (5e-5, 5e-5), "output1": (5e-5, 5e-5)},
    )


def wide_file(prep):
    return (
        WIDE_HEAD
        + wide_case(prep, "gfx908.tail_wide_pair", 3, 64, 2, True)
        + wide_case(prep, "gfx908.tail_wide_pair_scalar", 1, 70, 1, False)
    )


HEAD_HEAD = """kernel.decl @llm.portable.head_logits_rows_q8(%vocab: index, %rows: index) launch(%width: index, %vocab: index, %rows: index, %tag: index, %stride: offset, %control: buffer, %input: buffer, %weight: buffer, %output: buffer)
"""


def head_case(prep, name, rows, output_count, vocab=256, k=3072):
    stride = (k // 32) * 34
    control = [0, 0, output_count]
    inp = [
        f32((((r * 7 + c * 3) % 17) - 8) / 16.0) for r in range(rows) for c in range(k)
    ]
    weight = bytearray(vocab * stride)
    for col in range(vocab):
        base = col * stride
        for block in range(k // 32):
            scale = struct.pack("<e", 0.0625 * (1 + ((col + block) % 3)))
            weight[base + block * 34 : base + block * 34 + 2] = scale
            for i in range(32):
                value = ((col * 5 + block * 7 + i * 3) % 7) - 3
                weight[base + block * 34 + 2 + i] = value & 0xFF
    out = [-777.0] * (rows * vocab)
    for r in range(output_count):
        for col in range(vocab):
            total = 0.0
            for block in range(k // 32):
                off = col * stride + block * 34
                scale = struct.unpack_from("<e", weight, off)[0]
                for i in range(32):
                    code = struct.unpack_from("<b", weight, off + 2 + i)[0]
                    total += inp[r * k + block * 32 + i] * (scale * code)
            out[r * vocab + col] = f32(total)
    command = f"""  %vocab = index.constant {vocab} : index
  %rows = index.constant {rows} : index
  %width = index.constant {k} : index
  %tag = index.constant 8 : index
  %stride = index.constant {stride} : offset
  kernel.launch @llm.portable.head_logits_rows_q8[%vocab, %rows](%width, %vocab, %rows, %tag, %stride, %control, %input, %weight, %product) : [index, index](index, index, index, index, offset, buffer, buffer, buffer, buffer)
"""
    return prep.scenario(
        name,
        [
            ("control", "i32", 3, -99),
            ("input", "f32", len(inp), -777.0),
            ("weight", "i8", len(weight), -7),
            ("product", "f32", len(out), -777.0),
        ],
        {
            "control": prep.bytes_of(control, "i"),
            "input": prep.bytes_of(inp, "f"),
            "weight": bytes(weight),
        },
        {"product": prep.bytes_of(out, "f")},
        command,
        approximate=("product",),
        tolerances={"product": (2e-4, 2e-4)},
        inactive=vocab if output_count < rows else 0,
    )


def head_file(prep):
    return (
        HEAD_HEAD
        + head_case(prep, "gfx908.tail_head_rows1", 1, 1)
        + head_case(prep, "gfx908.tail_head_rows4", 4, 3)
    )


LN_HEAD = """kernel.decl @mistral5.index_layernorm(%grid_rows: index) launch(%rows: index, %width: index, %control_origin: offset, %control: buffer, %input: buffer, %gamma: buffer, %bias: buffer, %output: buffer)
"""


def ln_case(prep, name, rows, width):
    control = [rows, 1, 0, rows, 0, 0, 0, -1]
    inp = [
        f32((((r * 13 + c * 5) % 29) - 14) / 16.0)
        for r in range(rows)
        for c in range(width)
    ]
    gamma = [f32(0.75 + (c % 7) / 16.0) for c in range(width)]
    bias = [f32((c % 5 - 2) / 16.0) for c in range(width)]
    expected = []
    for r in range(rows):
        row = inp[r * width : (r + 1) * width]
        mean = math.fsum(row) / width
        variance = math.fsum((x - mean) ** 2 for x in row) / width
        inverse = 1.0 / math.sqrt(variance + 1e-6)
        expected.extend(
            f32((x - mean) * inverse * g + b) for x, g, b in zip(row, gamma, bias)
        )
    command = f"""  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  %origin = index.constant 0 : offset
  kernel.launch @mistral5.index_layernorm[%rows](%rows, %width, %origin, %control, %input, %gamma, %bias, %output) : [index](index, index, offset, buffer, buffer, buffer, buffer, buffer)
"""
    return prep.scenario(
        name,
        [
            ("control", "i32", 8, -99),
            ("input", "f32", len(inp), -777.0),
            ("gamma", "f32", width, -777.0),
            ("bias", "f32", width, -777.0),
            ("output", "f32", len(expected), -777.0),
        ],
        {
            "control": prep.bytes_of(control, "i"),
            "input": prep.bytes_of(inp, "f"),
            "gamma": prep.bytes_of(gamma, "f"),
            "bias": prep.bytes_of(bias, "f"),
        },
        {"output": prep.bytes_of(expected, "f")},
        command,
        approximate=("output",),
        tolerances={"output": (5e-5, 5e-5)},
    )


def ln_file(prep):
    return (
        LN_HEAD
        + ln_case(prep, "gfx908.tail_ln_w3072", 2, 3072)
        + ln_case(prep, "gfx908.tail_ln_w128", 1, 128)
    )


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-2]}
    prep_path = Path(paths["preparation_subjects_fixtures.py"])
    sys.path.insert(0, str(prep_path.parent))
    sys.path.insert(0, str(prep_path.parent.parent))
    prep = load(str(prep_path), "tail_prep")
    mode, destination = sys.argv[-2:]
    if mode == "gdp":
        text = gdp_file(prep)
    elif mode == "wide":
        text = wide_file(prep)
    elif mode == "head":
        text = head_file(prep)
    elif mode == "ln":
        text = ln_file(prep)
    else:
        raise ValueError(f"unknown mode {mode}")
    Path(destination).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
