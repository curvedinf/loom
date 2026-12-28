#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Narrow-N prefill projection witnesses for the gfx908 wave64 path.

The exact-dyadic scenarios exercise tags 8 (Q8_0) and 0 (F32) through
@llm.projection.matrix with M, K, and N tails, inactive row counts, and output
guards. Two approximate witnesses retain the ordinary F32 association contract.
"""

import math
import random
import struct
import sys
from pathlib import Path

PREFIX = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
template.decl @llm.projection.matrix(%rows: index, %K: index, %N: index, %tag: index, %B: index, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)
"""


def pack(fmt, values):
    return struct.pack(f"<{len(values)}{fmt}", *values)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def q8_weight_blocks(k, n, seed):
    blobs = []
    scales = []
    codes = []
    for col in range(n):
        col_bytes = bytearray()
        col_scales = []
        col_codes = []
        for block in range(k // 32):
            scale_int = 1 + ((col * 7 + block * 5 + seed) % 3)
            block_codes = [
                ((i * 11 + col * 3 + block * 13 + seed) % 31) - 15 for i in range(32)
            ]
            col_bytes += struct.pack("<e", scale_int / 128.0)
            col_bytes += pack("b", block_codes)
            col_scales.append(scale_int)
            col_codes.append(block_codes)
        blobs.append(bytes(col_bytes))
        scales.append(col_scales)
        codes.append(col_codes)
    return b"".join(blobs), scales, codes


def exact_q8(rows, k, n, active, seed):
    assert k % 32 == 0 and k >= 32
    weights, scales, codes = q8_weight_blocks(k, n, seed)
    x_rows = [
        [((i * 7 + r * 5 + seed) % 17) - 8 for i in range(k)] for r in range(rows)
    ]
    inputs = pack("f", [value / 8.0 for row in x_rows for value in row])
    expected = []
    for r in range(rows):
        if r < active:
            for col in range(n):
                numerator = 0
                for block, block_codes in enumerate(codes[col]):
                    x_block = x_rows[r][block * 32 : block * 32 + 32]
                    numerator += scales[col][block] * sum(
                        code * x for code, x in zip(block_codes, x_block, strict=True)
                    )
                assert abs(numerator) < (1 << 24)
                expected.append(numerator / 1024.0)
        else:
            expected.extend([-99.0] * n)
    return inputs, weights, expected


def exact_f32(rows, k, n, active, seed):
    assert k % 16 == 0 and k >= 16
    weights = bytearray()
    w_rows = []
    for col in range(n):
        row = [((i * 5 + col * 7 + seed) % 17) - 8 for i in range(k)]
        w_rows.append(row)
        weights += pack("f", [value / 8.0 for value in row])
    x_rows = [
        [((i * 7 + r * 5 + seed) % 17) - 8 for i in range(k)] for r in range(rows)
    ]
    inputs = pack("f", [value / 8.0 for row in x_rows for value in row])
    expected = []
    for r in range(rows):
        if r < active:
            for col in range(n):
                numerator = sum(
                    w * x for w, x in zip(w_rows[col], x_rows[r], strict=True)
                )
                assert abs(numerator) < (1 << 24)
                expected.append(numerator / 64.0)
        else:
            expected.extend([-99.0] * n)
    return inputs, bytes(weights), expected


def approximate_q8(rows, k, n, active, seed):
    assert k % 32 == 0 and k >= 32
    rng = random.Random(seed)
    scale_values = [
        f32(struct.unpack("<e", struct.pack("<e", v))[0])
        for v in (0.01171875, 0.0234375, 0.0390625, 0.0625, 0.09375)
    ]
    weights = bytearray()
    decoded = []
    for col in range(n):
        col_bytes = bytearray()
        col_values = []
        for _ in range(k // 32):
            scale = rng.choice(scale_values)
            block_codes = [rng.randrange(-63, 64) for _ in range(32)]
            col_bytes += struct.pack("<e", scale)
            col_bytes += pack("b", block_codes)
            col_values.extend(code * scale for code in block_codes)
        weights += col_bytes
        decoded.append(col_values)
    x_rows = []
    for _ in range(rows):
        row = [f32(rng.uniform(-1.0, 1.0)) for _ in range(k)]
        x_rows.append(row)
    inputs = pack("f", [value for row in x_rows for value in row])
    expected = []
    for r in range(rows):
        if r < active:
            for col in range(n):
                expected.append(
                    f32(
                        math.fsum(
                            x * w for x, w in zip(x_rows[r], decoded[col], strict=True)
                        )
                    )
                )
        else:
            expected.extend([-99.0] * n)
    return inputs, bytes(weights), expected


def approximate_f32(rows, k, n, active, seed):
    assert k % 16 == 0 and k >= 16
    rng = random.Random(seed)
    weights = bytearray()
    w_rows = []
    for _ in range(n):
        row = [f32(rng.uniform(-0.5, 0.5)) for _ in range(k)]
        w_rows.append(row)
        weights += pack("f", row)
    x_rows = [[f32(rng.uniform(-1.0, 1.0)) for _ in range(k)] for _ in range(rows)]
    inputs = pack("f", [value for row in x_rows for value in row])
    expected = []
    for r in range(rows):
        if r < active:
            for col in range(n):
                expected.append(
                    f32(
                        math.fsum(
                            x * w for x, w in zip(x_rows[r], w_rows[col], strict=True)
                        )
                    )
                )
        else:
            expected.extend([-99.0] * n)
    return inputs, bytes(weights), expected


def scenario(
    name, tag, rows, k, n, active, inputs, weights, expected, approximate=False
):
    assert len(expected) == rows * n
    out_size = rows * n + 8
    gold = pack("f", expected)
    control = pack("i", [active, 0, 0])
    if approximate:
        check = f"""      check.expect.approximate actual(%out) expected(%out) atol(0.0002) rtol(0.0002) nan(same) : tensor<{rows * n}xf32>, tensor<{rows * n}xf32>"""
    else:
        check = f"""      check.expect.bitwise actual(%out) expected(%out) : tensor<{rows * n}xf32>"""
    return f"""
global.rodata.def @narrow.{name}.control = bytes("{control.hex()}")
global.rodata.def @narrow.{name}.input = bytes("{inputs.hex()}")
global.rodata.def @narrow.{name}.weights = bytes("{weights.hex()}")
global.rodata.def @narrow.{name}.gold = bytes("{gold.hex()}")

func.def @narrow.{name}.init(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %control_bytes = index.constant 12 : offset
  %input_bytes = index.constant {len(inputs)} : offset
  %weight_bytes = index.constant {len(weights)} : offset
  %c = global.load @narrow.{name}.control : buffer
  %i = global.load @narrow.{name}.input : buffer
  %w = global.load @narrow.{name}.weights : buffer
  buffer.copy %c[%o], %control[%o], %control_bytes
  buffer.copy %i[%o], %input[%o], %input_bytes
  buffer.copy %w[%o], %weight[%o], %weight_bytes
  func.return
}}

func.def @narrow.{name}.expected(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %gold_bytes = index.constant {rows * n * 4} : offset
  %gold = global.load @narrow.{name}.gold : buffer
  buffer.copy %gold[%o], %output[%o], %gold_bytes
  func.return
}}

command.def public @narrow.{name}() launch(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %rows = index.constant {rows} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %tag = index.constant {tag} : index
  %bytes = index.constant {len(weights)} : index
  %w = buffer.view %weight[%o] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(%rows, %k, %n, %tag, %bytes, %control, %input, %w, %output) : (index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)
  command.return
}}

check.scenario @narrow.{name}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %control = check.generate.fill value(-99) : tensor<3xi32>
    %input = check.generate.fill value(99.0) : tensor<{rows * k}xf32>
    %weight = check.generate.fill value(99) : tensor<{len(weights)}xi8>
    %owner = check.generate.fill value(-99.0) : tensor<{out_size}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{out_size}xf32> -> tensor<{rows * n}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{out_size}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(rows * n + 4) * 4}) : tensor<{out_size}xf32> -> tensor<4xf32>
    check.generate<@narrow.{name}.init>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{rows * k}xf32>, tensor<{len(weights)}xi8>, tensor<{rows * n}xf32>) -> ()
    check.compare<@narrow.{name}, @narrow.{name}.expected>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{rows * k}xf32>, tensor<{len(weights)}xi8>, tensor<{rows * n}xf32>) -> () {{
{check}
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
    }}
  }}
  check.return
}}
"""


def main():
    out = Path(sys.argv[1])
    parts = [PREFIX]
    scenarios = []

    def add_exact(name, tag, rows, k, n, active, seed):
        if tag == 8:
            inputs, weights, expected = exact_q8(rows, k, n, active, seed)
        else:
            inputs, weights, expected = exact_f32(rows, k, n, active, seed)
        scenarios.append(
            (name, tag, rows, k, n, active, inputs, weights, expected, False)
        )

    def add_approx(name, tag, rows, k, n, active, seed):
        if tag == 8:
            inputs, weights, expected = approximate_q8(rows, k, n, active, seed)
        else:
            inputs, weights, expected = approximate_f32(rows, k, n, active, seed)
        scenarios.append(
            (name, tag, rows, k, n, active, inputs, weights, expected, True)
        )

    # Target-shaped narrow projections.
    add_exact("q8_m33_k3072_n6", 8, 33, 3072, 6, 33, 101)
    add_exact("q8_m17_k3040_n18", 8, 17, 3040, 18, 17, 102)
    add_exact("f32_m17_k3072_n4", 0, 17, 3072, 4, 17, 103)
    add_exact("f32_m17_k3056_n4", 0, 17, 3056, 4, 17, 104)
    # M grid maxima and tails.
    add_exact("q8_m512_k32_n6", 8, 512, 32, 6, 512, 105)
    add_exact("q8_m511_k96_n5", 8, 511, 96, 5, 511, 106)
    add_exact("f32_m512_k32_n3", 0, 512, 32, 3, 512, 107)
    add_exact("f32_m33_k48_n5", 0, 33, 48, 5, 33, 108)
    # Small K tails and inactive row counts.
    add_exact("q8_m17_k96_n7", 8, 17, 96, 7, 17, 109)
    add_exact("q8_m33_k96_n17_a11", 8, 33, 96, 17, 11, 110)
    add_exact("q8_m17_k96_n6_a0", 8, 17, 96, 6, 0, 111)
    add_exact("f32_m17_k48_n1", 0, 17, 48, 1, 17, 112)
    add_exact("f32_m33_k80_n5_a13", 0, 33, 80, 5, 13, 113)
    add_exact("f32_m17_k48_n4_a0", 0, 17, 48, 4, 0, 114)
    add_exact("q8_m17_k32_n4", 8, 17, 32, 4, 17, 115)
    add_exact("f32_m17_k16_n4", 0, 17, 16, 4, 17, 116)
    # N tails across vector group boundaries and the N=64 fallback.
    for tag in (8, 0):
        label = "q8" if tag == 8 else "f32"
        k = 64 if tag == 8 else 32
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 31, 32, 33, 63, 64):
            add_exact(f"{label}_n{n}", tag, 17, k, n, 17, 200 + n + tag)
    # Typical association witnesses.
    add_approx("q8_m19_k1056_n18_approx", 8, 19, 1056, 18, 19, 301)
    add_approx("f32_m19_k1056_n4_approx", 0, 19, 1056, 4, 19, 302)

    for s in scenarios:
        parts.append(scenario(*s))
    out.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {out} ({len(scenarios)} scenarios)")


if __name__ == "__main__":
    main()
