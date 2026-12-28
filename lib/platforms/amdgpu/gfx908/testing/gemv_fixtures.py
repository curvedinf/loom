#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent gfx908 Q8_0 decode GEMV witnesses.

Every scenario goes through @llm.projection.matrix with rows=1 and tag=8 so the
linked library selects shape-keyed staged providers for aligned K in {768,
1024, 1536, 2048, 3072, 4096}, stages full rows in LDS for 1024-aligned K in
(4096, 12288] (5120, 9216, 12288), falls back to the generic Q8_0 GEMV for
other K multiples of 32 (288, 1056, 3104), and exercises output-column tails,
inactive rows (count=0), active multi-row counts (count>1), N<=256 one-row and
N>256 four-row/tiled dispatch, and guard regions around the output. Inputs and
Q8_0 wire bytes are constructed so every product and partial sum is an exact
dyadic value in binary32; the expected outputs are computed independently in
Python integer arithmetic and compared bitwise.
"""

import struct
import sys
from pathlib import Path

SCENARIOS = [
    ("k1024_n1", 1024, 1, 1, 11),
    ("k1024_n5", 1024, 5, 1, 12),
    ("k2048_n7", 2048, 7, 1, 13),
    ("k2048_n13", 2048, 13, 1, 14),
    ("k3072_n3", 3072, 3, 1, 15),
    ("k3072_n17", 3072, 17, 1, 16),
    ("k1024_n5_inactive", 1024, 5, 0, 17),
    ("k3072_n3_inactive", 3072, 3, 0, 18),
    ("k768_n5_c1", 768, 5, 1, 21),
    ("k768_n13_c2", 768, 13, 2, 22),
    ("k768_n3_c0", 768, 3, 0, 23),
    ("k1536_n7_c1", 1536, 7, 1, 24),
    ("k1536_n17_c2", 1536, 17, 2, 25),
    ("k1536_n3_c0", 1536, 3, 0, 26),
    ("k4096_n5_c1", 4096, 5, 1, 27),
    ("k4096_n11_c2", 4096, 11, 2, 28),
    ("k4096_n3_c0", 4096, 3, 0, 29),
    ("k288_n5_c1", 288, 5, 1, 30),
    ("k1056_n7_c1", 1056, 7, 1, 31),
    ("k3104_n3_c1", 3104, 3, 1, 32),
    ("k1024_n5_c2", 1024, 5, 2, 33),
    ("k2048_n7_c2", 2048, 7, 2, 34),
    ("k3072_n17_c2", 3072, 17, 2, 35),
    ("k3072_n6_c1", 3072, 6, 1, 36),
    ("k3072_n18_c1", 3072, 18, 1, 37),
    ("k768_n257_c1", 768, 257, 1, 41),
    ("k1024_n257_c1", 1024, 257, 1, 42),
    ("k1536_n257_c1", 1536, 257, 1, 43),
    ("k2048_n257_c1", 2048, 257, 1, 44),
    ("k3072_n257_c1", 3072, 257, 1, 45),
    ("k4096_n257_c1", 4096, 257, 1, 46),
    ("k5120_n5_c1", 5120, 5, 1, 51),
    ("k5120_n3_c0", 5120, 3, 0, 52),
    ("k9216_n7_c1", 9216, 7, 1, 53),
    ("k12288_n5_c1", 12288, 5, 1, 54),
    ("k12288_n3_c2", 12288, 3, 2, 55),
    ("k12288_n7_c0", 12288, 7, 0, 56),
]

PREFIX = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
template.decl @llm.projection.matrix(%rows: index, %K: index, %N: index, %tag: index, %B: index, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)
"""


def pack(fmt, values):
    return struct.pack(f"<{len(values)}{fmt}", *values)


def build(k, n, count, seed):
    assert k % 32 == 0
    blocks = k // 32
    x_int = [((i * 7 + 5) % 65) - 32 for i in range(k)]
    weights = bytearray()
    outputs = []
    for row in range(n):
        numerator = 0
        for block in range(blocks):
            scale_int = 1 + ((row * 7 + block * 5 + seed) % 3)
            codes = [
                ((i * 11 + row * 3 + block * 13 + seed) % 63) - 31 for i in range(32)
            ]
            weights += struct.pack("<e", scale_int / 128.0)
            weights += pack("b", codes)
            block_sum = sum(codes[i] * x_int[block * 32 + i] for i in range(32))
            numerator += scale_int * block_sum
        assert abs(numerator) < (1 << 24)
        outputs.append(numerator / 1024.0)
    inputs = pack("f", [value / 8.0 for value in x_int])
    control = pack("i", [count, 0, 0])
    if count > 0:
        gold = outputs
    else:
        gold = [-99.0] * n
    return inputs, bytes(weights), control, pack("f", gold)


def scenario(name, k, n, count, seed):
    inputs, weights, control, gold = build(k, n, count, seed)
    output_size = n + 8
    return f"""
global.rodata.def @gemv_q8.{name}.control = bytes("{control.hex()}")
global.rodata.def @gemv_q8.{name}.input = bytes("{inputs.hex()}")
global.rodata.def @gemv_q8.{name}.weights = bytes("{weights.hex()}")
global.rodata.def @gemv_q8.{name}.gold = bytes("{gold.hex()}")

func.def @gemv_q8.{name}.init(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %control_bytes = index.constant 12 : offset
  %input_bytes = index.constant {len(inputs)} : offset
  %weight_bytes = index.constant {len(weights)} : offset
  %c = global.load @gemv_q8.{name}.control : buffer
  %i = global.load @gemv_q8.{name}.input : buffer
  %w = global.load @gemv_q8.{name}.weights : buffer
  buffer.copy %c[%o], %control[%o], %control_bytes
  buffer.copy %i[%o], %input[%o], %input_bytes
  buffer.copy %w[%o], %weight[%o], %weight_bytes
  func.return
}}

func.def @gemv_q8.{name}.expected(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %gold_bytes = index.constant {n * 4} : offset
  %gold = global.load @gemv_q8.{name}.gold : buffer
  buffer.copy %gold[%o], %output[%o], %gold_bytes
  func.return
}}

command.def public @gemv_q8.{name}() launch(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %rows = index.constant 1 : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %tag = index.constant 8 : index
  %bytes = index.constant {len(weights)} : index
  %w = buffer.view %weight[%o] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(%rows, %k, %n, %tag, %bytes, %control, %input, %w, %output) : (index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)
  command.return
}}

check.scenario @gemv_q8.{name}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %control = check.generate.fill value(-99) : tensor<3xi32>
    %input = check.generate.fill value(99.0) : tensor<{k}xf32>
    %weight = check.generate.fill value(99) : tensor<{len(weights)}xi8>
    %owner = check.generate.fill value(-99.0) : tensor<{output_size}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{output_size}xf32> -> tensor<{n}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{output_size}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(n + 4) * 4}) : tensor<{output_size}xf32> -> tensor<4xf32>
    check.generate<@gemv_q8.{name}.init>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{k}xf32>, tensor<{len(weights)}xi8>, tensor<{n}xf32>) -> ()
    check.compare<@gemv_q8.{name}, @gemv_q8.{name}.expected>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{k}xf32>, tensor<{len(weights)}xi8>, tensor<{n}xf32>) -> () {{
      check.expect.bitwise actual(%out) expected(%out) : tensor<{n}xf32>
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
    for name, k, n, count, seed in SCENARIOS:
        parts.append(scenario(name, k, n, count, seed))
    out.write_text("".join(parts))
    print(f"wrote {out} ({len(SCENARIOS)} scenarios)")


if __name__ == "__main__":
    main()
