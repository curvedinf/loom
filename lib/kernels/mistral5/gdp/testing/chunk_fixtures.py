# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Standalone chunk-vs-serial GDP recurrent witnesses for one 64-lane device.

The generated module keeps the library span contract (epoch control records
and a row table) behind fixed stubs, launches the chunk kernel and the serial
register kernel on the same span tables, and writes both realizations so the
driver can compare them without a host reference.
"""

import math
import random
import struct
import sys
from pathlib import Path

KERNEL = "//lib/kernels/mistral5/gdp:chunk.loom"
HEADER_WORDS = 3
SPAN_BYTES = 20
WORD = 4

# name, tokens, heads, kd, vd, updates, [(begin, end, position)], seed, profile
CASES = [
    ("one_step", 1, 2, 128, 16, 1, [(0, 1, 0)], 3, "normal"),
    ("two_steps_carried", 2, 2, 128, 16, 1, [(0, 2, 4)], 3, "normal"),
    ("three_steps_update3", 1, 2, 128, 16, 3, [(0, 1, 4)], 3, "normal"),
    ("fresh_six_steps", 2, 2, 128, 16, 3, [(0, 2, 0)], 3, "normal"),
    ("sixty_three", 21, 2, 128, 32, 3, [(0, 21, 9)], 3, "normal"),
    ("sixty_four", 64, 2, 128, 32, 1, [(0, 64, 0)], 3, "normal"),
    ("sixty_five", 65, 2, 128, 32, 1, [(0, 65, 7)], 3, "normal"),
    ("offset_two_hundred", 230, 2, 128, 32, 1, [(17, 217, 40)], 3, "normal"),
    ("offset_five_twelve", 600, 2, 128, 32, 1, [(80, 592, 40)], 3, "normal"),
    ("key_sixty_four", 21, 2, 64, 32, 3, [(0, 21, 3)], 4, "normal"),
    ("key_ninety_six", 21, 2, 96, 32, 3, [(0, 21, 3)], 4, "normal"),
    ("key_thirty_two", 21, 2, 32, 16, 3, [(0, 21, 3)], 4, "normal"),
    (
        "three_spans_one_empty",
        400,
        2,
        128,
        32,
        3,
        [(0, 300, 0), (300, 310, 120), (310, 310, 5)],
        5,
        "normal",
    ),
    ("served_prefill", 512, 24, 128, 64, 3, [(0, 512, 64)], 7, "normal"),
    ("tp64", 64, 6, 128, 64, 3, [(0, 64, 64)], 8, "normal"),
    ("tp119", 119, 6, 128, 64, 3, [(0, 119, 64)], 8, "normal"),
    ("tp256", 256, 6, 128, 64, 3, [(0, 256, 64)], 8, "normal"),
    ("tp512", 512, 6, 128, 64, 3, [(0, 512, 64)], 8, "normal"),
    ("pad64_47", 64, 6, 128, 64, 3, [(0, 47, 64)], 9, "normal"),
    (
        "pad256_4x47",
        256,
        6,
        128,
        64,
        3,
        [(0, 47, 64), (64, 111, 64), (128, 175, 64), (192, 239, 64)],
        9,
        "normal",
    ),
    ("harsh_decay", 128, 6, 128, 64, 3, [(0, 128, 64)], 11, "harsh_decay"),
    ("harsh_state", 128, 6, 128, 64, 3, [(0, 128, 64)], 12, "harsh_state"),
    ("harsh_v", 128, 6, 128, 64, 3, [(0, 128, 64)], 13, "harsh_v"),
    ("harsh_qk", 128, 6, 128, 64, 3, [(0, 128, 64)], 14, "harsh_qk"),
    ("overflow_state", 64, 6, 128, 64, 3, [(0, 64, 64)], 15, "overflow_state"),
    ("overflow_v", 64, 6, 128, 64, 3, [(0, 64, 64)], 16, "overflow_v"),
    ("zero_decay", 128, 6, 128, 64, 3, [(0, 119, 64)], 21, "zero_decay"),
    (
        "zero_decay_edges",
        128,
        6,
        128,
        64,
        3,
        [(0, 119, 64)],
        22,
        "zero_decay_edges",
    ),
    ("zero_decay_all", 64, 6, 128, 64, 3, [(0, 64, 64)], 23, "zero_decay_all"),
    (
        "underflow_decay",
        128,
        6,
        128,
        64,
        3,
        [(0, 119, 64)],
        24,
        "underflow_decay",
    ),
]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def npy(path, values, dtype, shape):
    header = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}"
    padding = (64 - (10 + len(header) + 1) % 64) % 64
    with open(path, "wb") as file:
        file.write(
            b"\x93NUMPY" + b"\x01\x00" + struct.pack("<H", len(header) + padding + 1)
        )
        file.write(header.encode() + b" " * padding + b"\n")
        if dtype == "<f4":
            file.write(struct.pack(f"<{len(values)}f", *values))
        else:
            file.write(struct.pack(f"<{len(values)}i", *values))


def npy64(path, values):
    header = "{'descr': '<i8', 'fortran_order': False, 'shape': (%d,), }" % len(values)
    padding = (64 - (10 + len(header) + 1) % 64) % 64
    with open(path, "wb") as file:
        file.write(
            b"\x93NUMPY" + b"\x01\x00" + struct.pack("<H", len(header) + padding + 1)
        )
        file.write(header.encode() + b" " * padding + b"\n")
        file.write(struct.pack(f"<{len(values)}q", *values))


def uniforms(count, rng, low, high):
    return [f32(rng.uniform(low, high)) for _ in range(count)]


def case(
    name, tokens, heads, kd, vd, updates, spans, seed, profile, directory, write_data
):
    rng = random.Random(seed)
    qk_limit = 200.0 if profile == "harsh_qk" else 2.0
    query = uniforms(tokens * heads * kd, rng, -qk_limit, qk_limit)
    key = uniforms(tokens * updates * heads * kd, rng, -qk_limit, qk_limit)
    if profile == "harsh_v":
        value = uniforms(tokens * updates * heads * vd, rng, -1500.0, 1500.0)
    elif profile == "overflow_v":
        value = uniforms(tokens * updates * heads * vd, rng, -1.0e5, 1.0e5)
    else:
        value = uniforms(tokens * updates * heads * vd, rng, -1.5, 1.5)
    if profile == "harsh_decay":
        decays = [
            f32(math.exp(rng.uniform(math.log(1.0e-6), 0.0)))
            for _ in range(tokens * heads)
        ]
    elif profile == "zero_decay":
        decays = [
            f32(0.0 if index % 5 == 0 else 0.9) for index in range(tokens * heads)
        ]
    elif profile == "zero_decay_all":
        decays = [f32(0.0) for _ in range(tokens * heads)]
    elif profile == "zero_decay_edges":
        edge_zero = {0, 1, 21, 22, 42, 63, 64, 65, 106, 118}
        decays = []
        for token in range(tokens):
            for head in range(heads):
                if token in edge_zero:
                    decay = 0.0
                elif (token + head) % 9 == 0:
                    decay = 1.0e-40
                elif (token + head) % 4 == 0:
                    decay = 0.99999994
                else:
                    decay = 0.9
                decays.append(f32(decay))
    elif profile == "underflow_decay":
        cycle = [
            1.401298464324817e-45,
            1.0e-40,
            1.0e-30,
            4.656612873077393e-10,
            9.313225746154785e-10,
            5.0e-9,
            0.99999994,
            0.9,
        ]
        decays = [f32(cycle[index % len(cycle)]) for index in range(tokens * heads)]
    else:
        decays = [
            f32(
                rng.uniform(0.8, 1.0)
                if rng.random() < 0.5
                else 1.0 - rng.random() * 0.01
            )
            for _ in range(tokens * heads)
        ]
    betas = uniforms(tokens * updates * heads, rng, -4.0, 4.0)
    words = heads * vd * kd
    if profile == "harsh_state":
        state = uniforms(2 * words * len(spans), rng, -1.0e4, 1.0e4)
    elif profile == "overflow_state":
        state = uniforms(2 * words * len(spans), rng, -1.0e5, 1.0e5)
    else:
        state = uniforms(2 * words * len(spans), rng, -0.4, 0.4)
    output = [-71.0] * (tokens * heads * vd)
    # Epoch header (token count, span count, output count), one five-word
    # control record per span (count, position, begin, resident row, output
    # index) and one four-word row-table entry per span (anchor, writer, K/V,
    # fork position). A span at its fork position reads the anchor; later
    # epochs read the private writer.
    epoch = [tokens, len(spans), 0]
    rows = []
    for index, (begin, end, position) in enumerate(spans):
        epoch.extend([end - begin, position, begin, index, -1])
        rows.extend(
            [
                4 * words * 2 * index,
                4 * words * (2 * index + 1),
                0,
                max(position - 1, 0),
            ]
        )
    tensors = {
        "epoch": (epoch, "<i4", len(epoch), "i"),
        "rows": (rows, "<i8", None, "q"),
        "query": (query, "<f4", len(query), "f"),
        "key": (key, "<f4", len(key), "f"),
        "value": (value, "<f4", len(value), "f"),
        "decays": (decays, "<f4", len(decays), "f"),
        "betas": (betas, "<f4", len(betas), "f"),
        "state": (state, "<f4", len(state), "f"),
        "output": (output, "<f4", len(output), "f"),
    }
    if write_data:
        for role, (values, dtype, _, _) in tensors.items():
            path = directory / f"{name}.{role}.npy"
            if dtype == "<i8":
                npy64(path, values)
            else:
                npy(path, values, dtype, (len(values),))
    kinds = {
        "<i4": "i32",
        "<i8": "i64",
        "<f4": "f32",
    }
    args = ", ".join(f"%{role}: buffer" for role in tensors)
    vals = ", ".join(f"%{role}" for role in tensors)
    types = ", ".join(f"tensor<{len(v[0])}x{kinds[v[1]]}>" for v in tensors.values())
    reads = "".join(
        f'    %{role} = check.file.read.npy path("{name}.{role}.npy") : tensor<{len(v[0])}x{kinds[v[1]]}>\n'
        for role, v in tensors.items()
    )
    launch = (
        f"kernel.launch @llm.mistral5.gdp.{{kernel}}[%heads, %vd, %spans](%tokens, %heads, %kd, %vd, %updates, "
        "%layer, %epoch, %rows, %query, %key, %value, %decays, %betas, %state, %output) : "
        "[index, index, index](index, index, index, index, index, offset, buffer, buffer, buffer, buffer, "
        "buffer, buffer, buffer, buffer, buffer)"
    )
    constants = (
        "".join(
            f"  %{role} = index.constant {size} : index\n"
            for role, size in (
                ("tokens", tokens),
                ("heads", heads),
                ("kd", kd),
                ("vd", vd),
                ("updates", updates),
                ("spans", len(spans)),
            )
        )
        + "  %layer = index.constant 0 : offset\n"
    )
    out_words = tokens * heads * vd
    return f"""command.def public @{name}.chunk() launch({args}) {{
{constants}  {launch.format(kernel="recurrent_chunk")}
  command.return
}}

command.def public @{name}.serial() launch({args}) {{
{constants}  {launch.format(kernel="recurrent_register")}
  command.return
}}

func.def @{name}.noop({args}) {{
  func.return
}}

check.scenario @{name}.chunk_run {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{reads}    check.compare<@{name}.chunk, @{name}.noop>({vals}) : ({types}) -> () {{
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<{len(epoch)}xi32>
      check.file.write.npy value(%output) path("out.npy") mode(always) : tensor<{out_words}xf32>
      check.file.write.npy value(%state) path("final.npy") mode(always) : tensor<{len(state)}xf32>
    }}
  }}
  check.return
}}

check.scenario @{name}.chunk_repeat {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{reads}    check.compare<@{name}.chunk, @{name}.noop>({vals}) : ({types}) -> () {{
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<{len(epoch)}xi32>
      check.file.write.npy value(%output) path("out.npy") mode(always) : tensor<{out_words}xf32>
      check.file.write.npy value(%state) path("final.npy") mode(always) : tensor<{len(state)}xf32>
    }}
  }}
  check.return
}}

check.scenario @{name}.serial_run {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{reads}    check.compare<@{name}.serial, @{name}.noop>({vals}) : ({types}) -> () {{
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<{len(epoch)}xi32>
      check.file.write.npy value(%output) path("out.npy") mode(always) : tensor<{out_words}xf32>
      check.file.write.npy value(%state) path("final.npy") mode(always) : tensor<{len(state)}xf32>
    }}
  }}
  check.return
}}
"""


DECLARATIONS = """kernel.decl @llm.mistral5.gdp.recurrent_chunk(%heads: index, %vd: index, %spans: index) launch(%tokens: index, %state_heads: index, %kd: index, %value_width: index, %updates: index, %layer: offset, %epoch: buffer, %rows: buffer, %query: buffer, %key: buffer, %value: buffer, %decays: buffer, %betas: buffer, %state: buffer, %output: buffer)

kernel.decl @llm.mistral5.gdp.recurrent_register(%heads: index, %vd: index, %spans: index) launch(%tokens: index, %state_heads: index, %kd: index, %value_width: index, %updates: index, %layer: offset, %epoch: buffer, %rows: buffer, %query: buffer, %key: buffer, %value: buffer, %decays: buffer, %betas: buffer, %state: buffer, %output: buffer)
"""


def main():
    # usage: chunk_fixtures.py OUTPUT_DIR module|data CASE...
    output = Path(sys.argv[1])
    mode = sys.argv[2]
    cases = sys.argv[3:]
    text = [DECLARATIONS]
    for case_name in cases:
        spec = next(c for c in CASES if c[0] == case_name)
        text.append(case(*spec, directory=output, write_data=mode == "data"))
    if mode == "module":
        (output / "chunk_scenarios.loom").write_text("\n".join(text))
    else:
        (output / "cases.txt").write_text("\n".join(cases) + "\n")


if __name__ == "__main__":
    main()
