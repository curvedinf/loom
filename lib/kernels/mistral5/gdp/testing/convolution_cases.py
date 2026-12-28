# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Exercise the three production GDP convolution streams without a checkpoint."""

from pathlib import Path
import math
import struct
import sys

from goldens import bf16, bf16_bits, convolution_sample, data, floats, initializer

WIDTHS = {"q": 24 * 128, "k": 24 * 128 * 3, "v": 24 * 64 * 3}
PERIOD = 4
TAPS = 4
HISTORY = TAPS - 1
KERNEL = "llm.mistral5.gdp.convolution_tiled"
BASELINE = "llm.mistral5.gdp.convolution_baseline"
FUSED = "llm.mistral5.gdp.convolution_qkv_tiled"
FUSED_DECAY = "llm.mistral5.gdp.convolution_qkv_decay_tiled"


def history_bytes(history):
    values = [bf16_bits(x) for channel in history for x in channel]
    return struct.pack(f"<{len(values)}H", *values)


def stream(width, rows, position):
    weights = [data(TAPS, channel + width) for channel in range(width)]
    if position:
        prior = [data(width, position - HISTORY + i) for i in range(HISTORY)]
        history = [list(map(bf16, channel)) for channel in zip(*prior)]
    else:
        history = [[0.0] * HISTORY for _ in range(width)]
    anchor = history_bytes(history)
    inputs = [data(width, position + i) for i in range(min(rows, PERIOD))]
    # After HISTORY rows the output repeats with the input period.
    outputs = []
    for row in range(min(rows, HISTORY + PERIOD)):
        outputs.append(
            [
                convolution_sample(x, taps, channel)
                for x, taps, channel in zip(inputs[row % PERIOD], weights, history)
            ]
        )
    if rows > len(outputs):
        history = [
            [bf16(inputs[i % PERIOD][channel]) for i in range(rows - HISTORY, rows)]
            for channel in range(width)
        ]
    return (
        floats([x for taps in weights for x in taps]),
        anchor,
        history_bytes(history),
        floats([x for row in inputs for x in row]),
        floats([x for row in outputs for x in row]),
    )


def repeat_rows(symbol, arg, row_bytes, rows, prefix):
    return f"""
  %bank_{arg} = global.load @{symbol} : buffer
  %step_{arg} = index.constant {row_bytes} : offset
  %prefix_{arg} = index.constant {prefix} : index
  %rows_{arg} = index.constant {rows} : index
  scf.for %row_{arg} = [%first to %rows_{arg} step %one] {{
    %initial_{arg} = index.cmp ult, %row_{arg}, %prefix_{arg} : index
    %source_{arg} = scf.if %initial_{arg} -> (index) {{
      scf.yield %row_{arg} : index
    }} else {{
      %after_{arg} = index.sub %row_{arg}, %prefix_{arg} : index
      %periodic_{arg} = index.rem %after_{arg}, %period : index
      %at_{arg} = index.add %prefix_{arg}, %periodic_{arg} : index
      scf.yield %at_{arg} : index
    }}
    %from_{arg} = index.scale %source_{arg}, %step_{arg} : index, offset -> offset
    %to_{arg} = index.scale %row_{arg}, %step_{arg} : index, offset -> offset
    buffer.copy %bank_{arg}[%from_{arg}], %{arg}[%to_{arg}], %step_{arg}
  }}
"""


def repeated_initializer(name, args, fixed, rows, streams, widths, input_side):
    prelude = initializer(name + ".fixed", args, fixed)
    declarations = []
    repeat = []
    for leg, width in widths.items():
        arg = ("input_" if input_side else "output_") + leg
        symbol = name + "." + arg
        payload = streams[leg][3 if input_side else 4]
        declarations.append(f'global.rodata.def @{symbol} = bytes("{payload.hex()}")')
        repeat.append(
            repeat_rows(symbol, arg, width * 4, rows, 0 if input_side else HISTORY)
        )
    values = ", ".join(arg.split(":")[0] for arg in args.split(", "))
    types = ", ".join("buffer" for _ in args.split(", "))
    return "\n".join(
        [
            prelude,
            *declarations,
            f"func.def @{name}({args}) {{",
            f"  func.call @{name}.fixed({values}) : ({types})",
            "  %first = index.constant 0 : index",
            "  %one = index.constant 1 : index",
            f"  %period = index.constant {PERIOD} : index",
            *repeat,
            "  func.return",
            "}",
        ]
    )


def fixture(name, rows, position, widths, baseline, mapping=None):
    name = f"gdp_conv.{name}"
    mapping = mapping or {
        leg: (width, width, width, 0) for leg, width in widths.items()
    }
    streams = {leg: stream(width, rows, position) for leg, width in widths.items()}
    # For mapped channel layouts, keep the oracle's local taps but place them
    # at the rows the kernel's update-major/rank mapping selects in the full
    # weight tensor. Unselected rows hold unrelated finite values.
    mapped_weights = {}
    for leg, width in widths.items():
        weight_channels, full_group, local_group, head_base = mapping[leg]
        local_taps = struct.unpack(f"<{width * TAPS}f", streams[leg][0])
        full_rows = [
            data(TAPS, 10000 + row) for row in range(weight_channels)
        ]
        for channel in range(width):
            group, within = divmod(channel, local_group)
            row = group * full_group + head_base + within
            full_rows[row] = list(
                local_taps[channel * TAPS : (channel + 1) * TAPS]
            )
        mapped_weights[leg] = floats([x for taps in full_rows for x in taps])
    starts = {}
    anchor, saved = bytearray(), bytearray()
    for leg, (_, old, new, _, _) in streams.items():
        starts[leg] = len(anchor)
        padding = bytes([0xA5]) * (-len(old) % 256)
        anchor.extend((old if position else b"\xff" * len(old)) + padding)
        saved.extend(new + padding)
    writer = len(anchor)
    state = bytes(anchor) + b"\xa5" * writer
    assert not position or any(anchor)
    epoch = struct.pack("<8i", rows, 1, 0, rows, position, 0, 0, -1)
    row_binding = struct.pack("<4q", 0, writer, 0, position)
    fixed = dict(epoch=epoch, rows=row_binding, state=state)
    buffers = {key: f"tensor<{len(value)}xi8>" for key, value in fixed.items()}
    for leg, width in widths.items():
        weight = "weights_" + leg
        fixed[weight] = mapped_weights[leg]
        buffers[weight] = f"tensor<{len(fixed[weight])}xi8>"
        buffers["input_" + leg] = f"tensor<{rows * width}xf32>"
        buffers["output_" + leg] = f"tensor<{rows * width}xf32>"
    args = ", ".join(f"%{arg}: buffer" for arg in buffers)
    values = ", ".join(f"%{arg}" for arg in buffers)
    sig = ", ".join(buffers.values())
    defs = [
        repeated_initializer(name + ".init", args, fixed, rows, streams, widths, True),
        repeated_initializer(
            name + ".expected",
            args,
            {"state": bytes(anchor + saved)},
            rows,
            streams,
            widths,
            False,
        ),
    ]

    def command(suffix, kernel):
        lines = [
            f"command.def @{name}.{suffix}() launch({args}) {{",
            f"  %tokens = index.constant {rows} : index",
            "  %one = index.constant 1 : index",
            "  %zero = index.constant 0 : offset",
        ]
        for leg, width in widths.items():
            weight_channels, full_group, local_group, head_base = mapping[leg]
            lines.extend(
                [
                    f"  %width_{leg} = index.constant {width} : index",
                    f"  %origin_{leg} = index.constant {starts[leg]} : offset",
                    f"  %weight_channels_{leg} = index.constant {weight_channels} : index",
                    f"  %full_group_{leg} = index.constant {full_group} : index",
                    f"  %local_group_{leg} = index.constant {local_group} : index",
                    f"  %head_base_{leg} = index.constant {head_base} : index",
                    f"  %weight_origin_identity_{leg} = index.constant 0 : offset",
                    f"  kernel.launch @{kernel}[%width_{leg}, %one, %tokens](%tokens, %width_{leg}, %origin_{leg}, %weight_origin_identity_{leg}, %weight_channels_{leg}, %full_group_{leg}, %local_group_{leg}, %head_base_{leg}, %epoch, %rows, %input_{leg}, %weights_{leg}, %state, %output_{leg}) : [index, index, index](index, index, offset, offset, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)",
                ]
            )
        return "\n".join([*lines, "  command.return", "}"])

    def scenario(suffix, actual, expected):
        lines = [
            f"check.scenario @{name}.{suffix} {{",
            "  check.trial[1](%trial: index, %entropy: check.entropy) {",
        ]
        for arg, kind in buffers.items():
            fill = (
                "nan"
                if arg.startswith("output_")
                else ("0.0" if arg.startswith("input_") else "0")
            )
            lines.append(f"    %{arg} = check.generate.fill value({fill}) : {kind}")
        lines += [
            f"    check.generate<@{name}.init>({values}) : ({sig}) -> ()",
            f"    check.compare<@{name}.{actual}, @{name}.{expected}>({values}) : ({sig}) -> () {{",
        ]
        for arg in ("state", *(f"output_{leg}" for leg in widths)):
            lines.append(
                f"      check.expect.bitwise actual(%{arg}) expected(%{arg}) : {buffers[arg]}"
            )
        return "\n".join([*lines, "    }", "  }", "  check.return", "}"])

    defs += [
        command("optimized", KERNEL),
        scenario("optimized_check", "optimized", "expected"),
        f"check.benchmark<@{name}.optimized_check> @{name}.bench_optimized",
    ]
    if baseline:
        defs += [
            command("baseline", BASELINE),
            scenario("baseline_check", "baseline", "expected"),
            f"check.benchmark<@{name}.baseline_check> @{name}.bench_baseline",
        ]
    return "\n".join(defs)



def fused_fixture(name, widths, with_decay=False):
    rows, position, heads = 1, 2048, 2
    name = f"gdp_fused.{name}"
    streams = {leg: stream(width, rows, position) for leg, width in widths.items()}
    starts, anchor, saved = {}, bytearray(), bytearray()
    for leg, (_, old, new, _, _) in streams.items():
        starts[leg] = len(anchor)
        padding = bytes([0xA5]) * (-len(old) % 256)
        anchor.extend(old + padding)
        saved.extend(new + padding)
    writer = len(anchor)
    state = bytes(anchor) + b"\xa5" * writer
    epoch = struct.pack("<8i", rows, 1, 0, rows, position, 0, 0, -1)
    row_binding = struct.pack("<4q", 0, writer, 0, position)
    fixed = dict(epoch=epoch, rows=row_binding, state=state)
    buffers = {key: f"tensor<{len(value)}xi8>" for key, value in fixed.items()}
    for leg, width in widths.items():
        fixed["weights_" + leg] = streams[leg][0]
        buffers["weights_" + leg] = f"tensor<{len(fixed['weights_' + leg])}xi8>"
        for side in ("input_", "output_"):
            buffers[side + leg] = f"tensor<{rows * width}xf32>"
    if with_decay:
        baked = True
        decays_vals = [data(heads, 100 + h) for h in range(rows)]
        base_vals = [-0.5, 0.25][:heads]
        bias_vals = [0.125, -0.25][:heads]
        fixed.update(
            decays=floats([x for row in decays_vals for x in row]),
            a=floats(base_vals),
            bias=floats(bias_vals),
        )
        for key in ("decays", "a", "bias"):
            buffers[key] = f"tensor<{len(fixed[key])}xi8>"
        decay_expected = bytes()
        for h in range(heads):
            biased = decays_vals[0][h] + bias_vals[h]
            exponent = math.exp(-abs(biased))
            tail = exponent - 0.5 * exponent * exponent
            rounded = math.log1p(exponent)
            log = tail if exponent < 0.000244140625 else rounded
            positive = (biased if biased >= 0.0 else 0.0) + log
            decay_expected += struct.pack("<f", math.exp(base_vals[h] * positive))
        buffers["decay_output"] = f"tensor<{rows * heads}xf32>"
    args = ", ".join(f"%{arg}: buffer" for arg in buffers)
    values = ", ".join(f"%{arg}" for arg in buffers)
    sig = ", ".join(buffers.values())
    expected_payloads = {"state": bytes(anchor + saved)}
    if with_decay:
        expected_payloads["decay_output"] = decay_expected
    defs = [
        repeated_initializer(name + ".init", args, fixed, rows, streams, widths, True),
        repeated_initializer(name + ".expected", args, expected_payloads, rows, streams, widths, False),
    ]
    lines = [*defs, f"command.def @{name}.fused_actual() launch({args}) {{",
             f"  %tokens = index.constant {rows} : index",
             "  %one = index.constant 1 : index",
             "  %zero = index.constant 0 : offset"]
    for leg, width in widths.items():
        lines.extend([
            f"  %width_{leg} = index.constant {width} : index",
            f"  %layer_{leg} = index.constant {starts[leg]} : offset",
            f"  %channels_{leg} = index.constant {width} : index",
            f"  %origin_{leg} = index.constant 0 : offset",
            f"  %head_base_{leg} = index.constant 0 : index",
        ])
    if with_decay:
        lines.extend([
            f"  %heads = index.constant {heads} : index",
            "  %baked = scalar.constant true : i1",
        ])
    if with_decay:
        lines.append(
            f"  kernel.launch @{FUSED_DECAY}[%width_q, %width_k, %width_v, %heads, %one, %tokens](%tokens, %width_q, %width_k, %width_v, %layer_q, %origin_q, %channels_q, %channels_q, %width_q, %head_base_q, %layer_k, %origin_k, %channels_k, %channels_k, %width_k, %head_base_k, %layer_v, %origin_v, %channels_v, %channels_v, %width_v, %head_base_v, %epoch, %rows, %input_q, %input_k, %input_v, %weights_q, %weights_k, %weights_v, %state, %output_q, %output_k, %output_v, %heads, %baked, %epoch, %decays, %a, %bias, %decay_output)"
            " : [index, index, index, index, index, index](index, index, index, index, offset, offset, index, index, index, index, offset, offset, index, index, index, index, offset, offset, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, index, i1, buffer, buffer, buffer, buffer, buffer)"
        )
    else:
        lines.append(
            f"  kernel.launch @{FUSED}[%width_q, %width_k, %width_v, %one, %tokens](%tokens, %width_q, %width_k, %width_v, %layer_q, %origin_q, %channels_q, %channels_q, %width_q, %head_base_q, %layer_k, %origin_k, %channels_k, %channels_k, %width_k, %head_base_k, %layer_v, %origin_v, %channels_v, %channels_v, %width_v, %head_base_v, %epoch, %rows, %input_q, %input_k, %input_v, %weights_q, %weights_k, %weights_v, %state, %output_q, %output_k, %output_v)"
            " : [index, index, index, index, index](index, index, index, index, offset, offset, index, index, index, index, offset, offset, index, index, index, index, offset, offset, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
        )
    lines += ["  command.return", "}", f"check.scenario @{name}.fused {{",
              "  check.trial[1](%trial: index, %entropy: check.entropy) {"]
    for arg, kind in buffers.items():
        fill = "nan" if arg.startswith("output_") or arg == "decay_output" else ("0.0" if arg.startswith("input_") else "0")
        lines.append(f"    %{arg} = check.generate.fill value({fill}) : {kind}")
    lines += [
        f"    check.generate<@{name}.init>({values}) : ({sig}) -> ()",
        f"    check.compare<@{name}.fused_actual, @{name}.expected>({values}) : ({sig}) -> () {{",
    ]
    for arg in ("state", *(f"output_{leg}" for leg in widths)):
        lines.append(f"      check.expect.bitwise actual(%{arg}) expected(%{arg}) : {buffers[arg]}")
    if with_decay:
        lines.append(
            f"      check.expect.approximate actual(%decay_output) expected(%decay_output) atol(0.00002) rtol(0.00002) nan(same) : tensor<{rows * heads}xf32>, tensor<{rows * heads}xf32>"
        )
    lines += ["    }", "  }", "  check.return", "}"]
    lines.append(f"check.benchmark<@{name}.fused> @{name}.bench_fused")
    return "\n".join(lines)


def main():
    output = Path(sys.argv[1])
    baseline = "--baseline" in sys.argv[2:]
    kernels = [KERNEL, BASELINE] if baseline else [KERNEL]
    QKV_DECL = "kernel.decl @llm.mistral5.gdp.convolution_qkv_tiled(%q_channels: index, %k_channels: index, %v_channels: index, %spans: index, %tokens: index) launch(%tokens: index, %q_channels: index, %k_channels: index, %v_channels: index, %q_layer: offset, %q_origin: offset, %q_weight_channels: index, %q_full_group: index, %q_local_group: index, %q_head_base: index, %k_layer: offset, %k_origin: offset, %k_weight_channels: index, %k_full_group: index, %k_local_group: index, %k_head_base: index, %v_layer: offset, %v_origin: offset, %v_weight_channels: index, %v_full_group: index, %v_local_group: index, %v_head_base: index, %epoch: buffer, %rows: buffer, %q_input: buffer, %k_input: buffer, %v_input: buffer, %q_weights: buffer, %k_weights: buffer, %v_weights: buffer, %state: buffer, %q_output: buffer, %k_output: buffer, %v_output: buffer)"
    QKV_DECAY_DECL = "kernel.decl @llm.mistral5.gdp.convolution_qkv_decay_tiled(%q_channels: index, %k_channels: index, %v_channels: index, %heads: index, %spans: index, %tokens: index) launch(%tokens: index, %q_channels: index, %k_channels: index, %v_channels: index, %q_layer: offset, %q_origin: offset, %q_weight_channels: index, %q_full_group: index, %q_local_group: index, %q_head_base: index, %k_layer: offset, %k_origin: offset, %k_weight_channels: index, %k_full_group: index, %k_local_group: index, %k_head_base: index, %v_layer: offset, %v_origin: offset, %v_weight_channels: index, %v_full_group: index, %v_local_group: index, %v_head_base: index, %epoch: buffer, %rows: buffer, %q_input: buffer, %k_input: buffer, %v_input: buffer, %q_weights: buffer, %k_weights: buffer, %v_weights: buffer, %state: buffer, %q_output: buffer, %k_output: buffer, %v_output: buffer, %heads: index, %baked_decay: i1, %decay_count: buffer, %decays: buffer, %a: buffer, %bias: buffer, %decay_output: buffer)"
    lines = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT",
        QKV_DECL,
        QKV_DECAY_DECL,
        *(
            f"kernel.decl @{kernel}(%channels: index, %spans: index, %tokens: index) launch(%tokens: index, %columns: index, %layer: offset, %weight_origin: offset, %weight_channels: index, %full_group: index, %local_group: index, %head_base: index, %epoch: buffer, %rows: buffer, %input: buffer, %weights: buffer, %state: buffer, %output: buffer)"
            for kernel in kernels
        ),
        *(
            fixture(f"t{rows}_{mode}", rows, position, WIDTHS, baseline)
            for rows in (1, 512)
            for mode, position in (("fresh", 0), ("continuation", 2048))
        ),
        fixture("partial_tile", 1, 2048, {"q": 65, "k": 129, "v": 67}, baseline),
        fixture(
            "mapped_rank",
            4,
            16,
            {"q": 3, "k": 6, "v": 6},
            baseline,
            {"q": (6, 6, 3, 3), "k": (12, 4, 2, 2), "v": (12, 4, 2, 2)},
        ),
        fused_fixture("qkv", {"q": 65, "k": 129, "v": 67}),
        fused_fixture("qkv_decay", {"q": 65, "k": 129, "v": 67}, with_decay=True),
    ]
    output.write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
