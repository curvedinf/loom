#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Generate wave64 (gfx908) routing and small-MXFP4 expert regression fixtures.

The expected values are computed by independent Python scalar math from fixed
deterministic inputs; no GPU output is captured. Routing uses exact dyadic dot
inputs so wave32 and wave64 targets agree on selection, and the wide-corrected
case exercises a 288-expert bank whose 320-thread wave64 workgroup rounds up.
The grouped-expert case uses 576x320-class small geometry: K=96 is a multiple
of 32 but not 256 and N=320 is a multiple of 64 but not 256.

The wide fused projection (more than 256 experts) has two additional forms of
coverage. One scenario compares the two-tokens-per-workgroup projection's
logits bitwise against exact host math on dyadic inputs. Three more run it
beside the one-token-per-workgroup projection on full-mantissa inputs and
compare the two logit buffers byte for byte on the device, which is what shows
the two keep the same dot-product order.
"""

import importlib.util
import math
from pathlib import Path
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
    value = f32(value)
    if value >= 0:
        exponential = math.exp(-value)
        return f32(1.0 / (1.0 + exponential))
    exponential = math.exp(value)
    return f32(exponential / (1.0 + exponential))


def selection(logits, bias, topk, scale, groups=0, selected=0):
    experts = len(logits)
    probabilities = [sigmoid(value) for value in logits]
    scores = [f32(p + b) for p, b in zip(probabilities, bias)]
    if groups:
        assert experts % groups == 0
        width = experts // groups
        totals = []
        for group in range(groups):
            members = sorted(scores[group * width : (group + 1) * width], reverse=True)
            totals.append(f32(f32(members[0]) + f32(members[1])))
        eligible = []
        for group in range(groups):
            rank = sum(
                1
                for other in range(groups)
                if totals[other] > totals[group]
                or (totals[other] == totals[group] and other < group)
            )
            if rank < selected:
                eligible.extend(range(group * width, (group + 1) * width))
        if selected < groups:
            ordered_groups = sorted(range(groups), key=lambda g: (-totals[g], g))
            margin = abs(
                totals[ordered_groups[selected - 1]] - totals[ordered_groups[selected]]
            )
            assert margin > 1e-3, ("group margin", margin, totals)
    else:
        eligible = list(range(experts))
    ordered = sorted(eligible, key=lambda e: (-scores[e], e))
    ids = ordered[:topk]
    if topk < len(ordered):
        margin = scores[ids[-1]] - scores[ordered[topk]]
        assert margin > 1e-3, ("expert margin", margin, ids, ordered[topk])
    if topk > 1:
        assert min(scores[ids[i]] - scores[ids[i + 1]] for i in range(topk - 1)) > 1e-4
    total = 0.0
    for expert in ids:
        total = f32(total + probabilities[expert])
    denominator = max(total, 6.103515625e-05)
    weights = [f32(f32(probabilities[expert] / denominator) * scale) for expert in ids]
    return ids, weights


def routing_file(prep):
    lines = []
    # Grouped routing through the production wide_topk singleton template:
    # experts=256, width=512, groups=8, selected groups=4, top=8, scale=3.
    tokens, experts, width, topk, groups, selected = 1, 256, 512, 8, 8, 4
    scale = f32(3.0)
    inputs = [
        [f32((((k * 3) % 11) - 5) / 8.0) for k in range(width)] for _ in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 5) % 13) - 6) / 8.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 7 + 1) % 19) - 9) / 8.0) for e in range(experts)]
    logits = [
        [f32(sum(x[k] * router[e][k] for k in range(width))) for e in range(experts)]
        for x in inputs
    ]
    ids, weights = selection(
        logits[0], bias, topk, scale, groups=groups, selected=selected
    )
    lines.append(
        "template.decl @llm.routing.wide_topk(%tokens: index, %experts: index, %width: index, %top: index, %scale: f32, %biased: i1, %softmax: i1, %normalization: index, %groups: index, %selected: index, %input: view<[%tokens]x[%width]xf32>, %router: view<[%experts]x[%width]xf32>, %count: view<3xi32>, %bias: view<[%experts]xf32>, %ids: view<[%tokens]x[%top]xi32>, %weights: view<[%tokens]x[%top]xf32>)\n"
    )
    command = """  %tokens = index.constant 1 : index
  %experts = index.constant 256 : index
  %width = index.constant 512 : index
  %top = index.constant 8 : index
  %scale = scalar.constant 3.0 : f32
  %biased = scalar.constant true : i1
  %softmax = scalar.constant false : i1
  %normalization = index.constant 0 : index
  %groups = index.constant 8 : index
  %selected = index.constant 4 : index
  %origin = index.constant 0 : offset
  %input_view = buffer.view %input[%origin] : buffer -> view<1x512xf32>
  %router_view = buffer.view %router[%origin] : buffer -> view<256x512xf32>
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %bias_view = buffer.view %bias[%origin] : buffer -> view<256xf32>
  %ids_view = buffer.view %ids[%origin] : buffer -> view<1x8xi32>
  %weights_view = buffer.view %weights[%origin] : buffer -> view<1x8xf32>
  template.apply<@llm.routing.wide_topk>(%tokens, %experts, %width, %top, %scale, %biased, %softmax, %normalization, %groups, %selected, %input_view, %router_view, %count_view, %bias_view, %ids_view, %weights_view) : (index, index, index, index, f32, i1, i1, index, index, index, view<1x512xf32>, view<256x512xf32>, view<3xi32>, view<256xf32>, view<1x8xi32>, view<1x8xf32>)
"""
    lines.append(
        prep.scenario(
            "gfx908.routing_grouped",
            [
                ("input", "f32", tokens * width, -777.0),
                ("router", "f32", experts * width, -777.0),
                ("bias", "f32", experts, -777.0),
                ("count", "i32", 3, -99),
                ("ids", "i32", tokens * topk, -99),
                ("weights", "f32", tokens * topk, -777.0),
            ],
            {
                "input": prep.bytes_of([v for row in inputs for v in row], "f"),
                "router": prep.bytes_of([v for row in router for v in row], "f"),
                "bias": prep.bytes_of(bias, "f"),
                "count": prep.bytes_of([1, 0, 0], "i"),
            },
            {
                "ids": prep.bytes_of(ids, "i"),
                "weights": prep.bytes_of(weights, "f"),
            },
            command,
            approximate=("weights",),
            tolerances={"weights": (2e-4, 5e-4)},
        )
    )

    # Wide corrected selection: 288 experts require 320 threads on wave64.
    lines.append(
        "kernel.decl @llm.routing.sigmoid_wide_corrected(%tokens: index) "
        "launch(%tokens_arg: index, %scale: f32, %logits: buffer, %count: buffer, %bias: buffer, %ids: buffer, %wts: buffer)\n"
    )
    wide_tokens, wide_experts, wide_topk = 2, 288, 8
    wide_scale = f32(1.0)
    wide_logits = [
        [f32((((e * 7 + token) % 19) - 9) / 4.0) for e in range(wide_experts)]
        for token in range(wide_tokens)
    ]
    wide_bias = [f32((((e * 11 + 3) % 23) - 11) / 16.0) for e in range(wide_experts)]
    wide_ids = [[0] * wide_topk for _ in range(wide_tokens)]
    wide_weights = [[0.0] * wide_topk for _ in range(wide_tokens)]
    for token in range(wide_tokens):
        wide_ids[token], wide_weights[token] = selection(
            wide_logits[token], wide_bias, wide_topk, wide_scale
        )
    wide_command = """  %tokens = index.constant 2 : index
  %scale = scalar.constant 1.0 : f32
  %origin = index.constant 0 : offset
  kernel.launch @llm.routing.sigmoid_wide_corrected[%tokens](%tokens, %scale, %logits, %count, %bias, %ids, %weights) : [index](index, f32, buffer, buffer, buffer, buffer, buffer)
"""
    lines.append(
        prep.scenario(
            "gfx908.routing_wide_corrected",
            [
                ("logits", "f32", wide_tokens * wide_experts, -777.0),
                ("bias", "f32", wide_experts, -777.0),
                ("count", "i32", 3, -99),
                ("ids", "i32", wide_tokens * wide_topk, -99),
                ("weights", "f32", wide_tokens * wide_topk, -777.0),
            ],
            {
                "logits": prep.bytes_of([v for row in wide_logits for v in row], "f"),
                "bias": prep.bytes_of(wide_bias, "f"),
                "count": prep.bytes_of([wide_tokens, 0, 0], "i"),
            },
            {
                "ids": prep.bytes_of([v for row in wide_ids for v in row], "i"),
                "weights": prep.bytes_of([v for row in wide_weights for v in row], "f"),
            },
            wide_command,
            approximate=("weights",),
            tolerances={"weights": (2e-4, 5e-4)},
        )
    )
    # Un-grouped production wide routing: exercises the split-K singleton
    # projection and packed-key selection path with independent F64 goldens.
    tokens, experts, width, topk = 1, 512, 512, 10
    scale = f32(3.16)
    inputs = [
        [f32((((k * 5) % 17) - 8) / 32.0) for k in range(width)] for _ in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 3) % 23) - 11) / 32.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 37) % 512) - 256) / 64.0) for e in range(experts)]
    logits = [
        [f32(sum(x[k] * router[e][k] for k in range(width))) for e in range(experts)]
        for x in inputs
    ]
    ids, weights = selection(logits[0], bias, topk, scale)
    command = f"""  %tokens = index.constant 1 : index
  %experts = index.constant {experts} : index
  %width = index.constant {width} : index
  %top = index.constant {topk} : index
  %scale = scalar.constant 3.1600000000000001 : f32
  %biased = scalar.constant true : i1
  %softmax = scalar.constant false : i1
  %normalization = index.constant 0 : index
  %groups = index.constant 0 : index
  %selected = index.constant 0 : index
  %origin = index.constant 0 : offset
  %input_view = buffer.view %input[%origin] : buffer -> view<1x512xf32>
  %router_view = buffer.view %router[%origin] : buffer -> view<512x512xf32>
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %bias_view = buffer.view %bias[%origin] : buffer -> view<512xf32>
  %ids_view = buffer.view %ids[%origin] : buffer -> view<1x{topk}xi32>
  %weights_view = buffer.view %weights[%origin] : buffer -> view<1x{topk}xf32>
  template.apply<@llm.routing.wide_topk>(%tokens, %experts, %width, %top, %scale, %biased, %softmax, %normalization, %groups, %selected, %input_view, %router_view, %count_view, %bias_view, %ids_view, %weights_view) : (index, index, index, index, f32, i1, i1, index, index, index, view<1x512xf32>, view<512x512xf32>, view<3xi32>, view<512xf32>, view<1x{topk}xi32>, view<1x{topk}xf32>)
"""
    lines.append(
        prep.scenario(
            "gfx908.routing_wide_ungrouped",
            [
                ("input", "f32", tokens * width, -777.0),
                ("router", "f32", experts * width, -777.0),
                ("bias", "f32", experts, -777.0),
                ("count", "i32", 3, -99),
                ("ids", "i32", tokens * topk, -99),
                ("weights", "f32", tokens * topk, -777.0),
            ],
            {
                "input": prep.bytes_of([v for row in inputs for v in row], "f"),
                "router": prep.bytes_of([v for row in router for v in row], "f"),
                "bias": prep.bytes_of(bias, "f"),
                "count": prep.bytes_of([1, 0, 0], "i"),
            },
            {
                "ids": prep.bytes_of(ids, "i"),
                "weights": prep.bytes_of(weights, "f"),
            },
            command,
            approximate=("weights",),
            tolerances={"weights": (2e-4, 5e-4)},
        )
    )

    # Direct selection with exact score ties verifies deterministic lower-id
    # ordering and round-ordered weight accumulation.
    lines.append(
        "kernel.decl @llm.routing.select_wide_singleton_logits() "
        "launch(%experts_arg: index, %top_arg: index, %scale: f32, %biased: i1, %softmax: i1, %normalization: index, %groups: index, %selected: index, %logits: buffer, %count: buffer, %bias: buffer, %ids: buffer, %weights: buffer)\n"
    )
    tie_experts, tie_topk = 512, 10
    tie_scale = f32(1.5)
    tie_logits = [f32((((e * 17) % 41) - 20) / 8.0) for e in range(tie_experts)]
    tie_bias = [f32((((e * 5) % 13) - 6) / 8.0) for e in range(tie_experts)]
    # Force exact ties at the top and one shared pair deeper in the ordering.
    tie_logits[400] = tie_logits[5]
    tie_bias[400] = tie_bias[5]
    tie_logits[17] = tie_logits[290]
    tie_bias[17] = tie_bias[290]
    tie_probs = [sigmoid(value) for value in tie_logits]
    tie_scores = [f32(p + b) for p, b in zip(tie_probs, tie_bias)]
    tie_order = sorted(range(tie_experts), key=lambda e: (-tie_scores[e], e))
    tie_ids = tie_order[:tie_topk]
    tie_total = 0.0
    for e in tie_ids:
        tie_total = f32(tie_total + tie_probs[e])
    tie_denom = max(tie_total, 6.103515625e-05)
    tie_weights = [f32(f32(tie_probs[e] / tie_denom) * tie_scale) for e in tie_ids]
    tie_command = """  %experts = index.constant 512 : index
  %top = index.constant 10 : index
  %scale = scalar.constant 1.5 : f32
  %biased = scalar.constant true : i1
  %softmax = scalar.constant false : i1
  %normalization = index.constant 0 : index
  %groups = index.constant 0 : index
  %selected = index.constant 0 : index
  kernel.launch @llm.routing.select_wide_singleton_logits(%experts, %top, %scale, %biased, %softmax, %normalization, %groups, %selected, %logits, %count, %bias, %ids, %weights) : (index, index, f32, i1, i1, index, index, index, buffer, buffer, buffer, buffer, buffer)
"""
    lines.append(
        prep.scenario(
            "gfx908.routing_wide_ties",
            [
                ("logits", "f32", tie_experts, -777.0),
                ("bias", "f32", tie_experts, -777.0),
                ("count", "i32", 3, -99),
                ("ids", "i32", tie_topk, -99),
                ("weights", "f32", tie_topk, -777.0),
            ],
            {
                "logits": prep.bytes_of(tie_logits, "f"),
                "bias": prep.bytes_of(tie_bias, "f"),
                "count": prep.bytes_of([1, 0, 0], "i"),
            },
            {
                "ids": prep.bytes_of(tie_ids, "i"),
                "weights": prep.bytes_of(tie_weights, "f"),
            },
            tie_command,
            approximate=("weights",),
            tolerances={"weights": (2e-4, 5e-4)},
        )
    )
    lines.extend(batch_routing_checks(prep))
    lines.extend(cluster_routing_checks(prep))
    lines.extend(wide_projection_checks(prep))
    return "".join(lines)


def batch_routing_checks(prep):
    """Production wide_topk template checks for the six-token prefill path.

    The first case spans two LDS width segments and a partial second tile, the
    second truncates the active count so later rows must be cleared, and the
    third forces exact top-score ties to preserve lower-expert ordering.
    """
    lines = []

    def command(tokens, experts, width, topk, scale, count):
        biased = "scalar.constant true : i1"
        command = f"""  %tokens = index.constant {tokens} : index
  %experts = index.constant {experts} : index
  %width = index.constant {width} : index
  %top = index.constant {topk} : index
  %scale = scalar.constant {scale!r} : f32
  %biased = {biased}
  %softmax = scalar.constant false : i1
  %normalization = index.constant 0 : index
  %groups = index.constant 0 : index
  %selected = index.constant 0 : index
  %origin = index.constant 0 : offset
  %input_view = buffer.view %input[%origin] : buffer -> view<{tokens}x{width}xf32>
  %router_view = buffer.view %router[%origin] : buffer -> view<{experts}x{width}xf32>
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %bias_view = buffer.view %bias[%origin] : buffer -> view<{experts}xf32>
  %ids_view = buffer.view %ids[%origin] : buffer -> view<{tokens}x{topk}xi32>
  %weights_view = buffer.view %weights[%origin] : buffer -> view<{tokens}x{topk}xf32>
  template.apply<@llm.routing.wide_topk>(%tokens, %experts, %width, %top, %scale, %biased, %softmax, %normalization, %groups, %selected, %input_view, %router_view, %count_view, %bias_view, %ids_view, %weights_view) : (index, index, index, index, f32, i1, i1, index, index, index, view<{tokens}x{width}xf32>, view<{experts}x{width}xf32>, view<3xi32>, view<{experts}xf32>, view<{tokens}x{topk}xi32>, view<{tokens}x{topk}xf32>)
"""
        return command

    def append_case(
        name,
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        count,
        ids,
        weights,
    ):
        lines.append(
            prep.scenario(
                name,
                [
                    ("input", "f32", tokens * width, -777.0),
                    ("router", "f32", experts * width, -777.0),
                    ("bias", "f32", experts, -777.0),
                    ("count", "i32", 3, -99),
                    ("ids", "i32", tokens * topk, -99),
                    ("weights", "f32", tokens * topk, -777.0),
                ],
                {
                    "input": prep.bytes_of([v for row in inputs for v in row], "f"),
                    "router": prep.bytes_of([v for row in router for v in row], "f"),
                    "bias": prep.bytes_of(bias, "f"),
                    "count": prep.bytes_of(count, "i"),
                },
                {
                    "ids": prep.bytes_of(ids, "i"),
                    "weights": prep.bytes_of(weights, "f"),
                },
                command(tokens, experts, width, topk, scale, count),
                approximate=("weights",),
                tolerances={"weights": (2e-4, 5e-4)},
            )
        )

    # Two width segments, partial second tile, and an uneven eight-wave bank.
    tokens, experts, width, topk = 7, 288, 2304, 8
    scale = f32(3.16)
    inputs = [
        [f32((((k * 5 + t * 3) % 17) - 8) / 32.0) for k in range(width)]
        for t in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 3) % 23) - 11) / 32.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 37) % 512) - 256) / 64.0) for e in range(experts)]
    ids, weights = [], []
    for row in inputs:
        logits = [
            f32(sum(row[k] * router[e][k] for k in range(width)))
            for e in range(experts)
        ]
        case_ids, case_weights = selection(logits, bias, topk, scale)
        ids.extend(case_ids)
        weights.extend(case_weights)
    append_case(
        "gfx908.routing_batch6_segments",
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        [tokens, 0, 0],
        ids,
        weights,
    )

    # Active-count truncation clears the remaining token rows.
    tokens, experts, width, topk, active = 7, 288, 512, 8, 5
    inputs = [
        [f32((((k * 5 + t * 3) % 17) - 8) / 32.0) for k in range(width)]
        for t in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 3) % 23) - 11) / 32.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 37) % 512) - 256) / 64.0) for e in range(experts)]
    ids, weights = [], []
    for token, row in enumerate(inputs):
        if token < active:
            logits = [
                f32(sum(row[k] * router[e][k] for k in range(width)))
                for e in range(experts)
            ]
            case_ids, case_weights = selection(logits, bias, topk, scale)
            ids.extend(case_ids)
            weights.extend(case_weights)
        else:
            ids.extend([0] * topk)
            weights.extend([0.0] * topk)
    append_case(
        "gfx908.routing_batch6_truncated",
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        [active, 0, 0],
        ids,
        weights,
    )

    # Exact top-score ties keep lower expert ids and deterministic weights.
    tokens, experts, width, topk = 5, 288, 512, 8
    scale = f32(3.0)
    inputs = [[f32(0.0)] * width for _ in range(tokens)]
    router = [[f32(0.0)] * width for _ in range(experts)]
    bias = [f32(0.5 if e % 2 == 0 else 0.0) for e in range(experts)]
    tie_ids = list(range(0, 16, 2))
    probability = sigmoid(0.0)
    total = f32(0.0)
    for _ in range(topk):
        total = f32(total + probability)
    denominator = max(total, 6.103515625e-05)
    tie_weight = f32(f32(probability / denominator) * scale)
    append_case(
        "gfx908.routing_batch6_ties",
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        [tokens, 0, 0],
        tie_ids * tokens,
        [tie_weight] * (tokens * topk),
    )
    return lines


def cluster_routing_checks(prep):
    """Production wide_topk checks for the cluster-routed prefill paths.

    The first case dispatches the eight-token cluster kernel across a partial
    active-count tail; the second and third exercise the general six-token
    cluster kernel across width segments, truncated rows, and a small bank.
    """
    lines = []

    def command(tokens, experts, width, topk, scale, active):
        command = f"""  %tokens = index.constant {tokens} : index
  %experts = index.constant {experts} : index
  %width = index.constant {width} : index
  %top = index.constant {topk} : index
  %scale = scalar.constant {scale!r} : f32
  %biased = scalar.constant true : i1
  %softmax = scalar.constant false : i1
  %normalization = index.constant 0 : index
  %groups = index.constant 0 : index
  %selected = index.constant 0 : index
  %origin = index.constant 0 : offset
  %input_view = buffer.view %input[%origin] : buffer -> view<{tokens}x{width}xf32>
  %router_view = buffer.view %router[%origin] : buffer -> view<{experts}x{width}xf32>
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %bias_view = buffer.view %bias[%origin] : buffer -> view<{experts}xf32>
  %ids_view = buffer.view %ids[%origin] : buffer -> view<{tokens}x{topk}xi32>
  %weights_view = buffer.view %weights[%origin] : buffer -> view<{tokens}x{topk}xf32>
  template.apply<@llm.routing.wide_topk>(%tokens, %experts, %width, %top, %scale, %biased, %softmax, %normalization, %groups, %selected, %input_view, %router_view, %count_view, %bias_view, %ids_view, %weights_view) : (index, index, index, index, f32, i1, i1, index, index, index, view<{tokens}x{width}xf32>, view<{experts}x{width}xf32>, view<3xi32>, view<{experts}xf32>, view<{tokens}x{topk}xi32>, view<{tokens}x{topk}xf32>)
"""
        return command

    def append_case(
        name,
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        count,
        ids,
        weights,
    ):
        lines.append(
            prep.scenario(
                name,
                [
                    ("input", "f32", tokens * width, -777.0),
                    ("router", "f32", experts * width, -777.0),
                    ("bias", "f32", experts, -777.0),
                    ("count", "i32", 3, -99),
                    ("ids", "i32", tokens * topk, -99),
                    ("weights", "f32", tokens * topk, -777.0),
                ],
                {
                    "input": prep.bytes_of([v for row in inputs for v in row], "f"),
                    "router": prep.bytes_of([v for row in router for v in row], "f"),
                    "bias": prep.bytes_of(bias, "f"),
                    "count": prep.bytes_of(count, "i"),
                },
                {
                    "ids": prep.bytes_of(ids, "i"),
                    "weights": prep.bytes_of(weights, "f"),
                },
                command(tokens, experts, width, topk, scale, count[0]),
                approximate=("weights",),
                tolerances={"weights": (2e-4, 5e-4)},
            )
        )

    # Eight-token cluster path: minimum qualifying shape with a truncated tail.
    tokens, experts, width, topk, active = 384, 512, 1536, 8, 381
    scale = f32(3.16)
    base = [f32((((k * 5) % 17) - 8) / 32.0) for k in range(width)]
    inputs = [base for _ in range(tokens)]
    router = [
        [f32((((k * 7 + e * 3) % 23) - 11) / 32.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 37) % 512) - 256) / 64.0) for e in range(experts)]
    row_logits = [
        f32(sum(base[k] * router[e][k] for k in range(width))) for e in range(experts)
    ]
    row_ids, row_weights = selection(row_logits, bias, topk, scale)
    ids, weights = [], []
    for token in range(tokens):
        if token < active:
            ids.extend(row_ids)
            weights.extend(row_weights)
        else:
            ids.extend([0] * topk)
            weights.extend([0.0] * topk)
    append_case(
        "gfx908.routing_batch8_cluster",
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        [active, 0, 0],
        ids,
        weights,
    )

    # General six-token cluster path: two width segments and truncated rows.
    tokens, experts, width, topk, active = 7, 128, 2304, 8, 5
    inputs = [
        [f32((((k * 5 + t * 3) % 17) - 8) / 32.0) for k in range(width)]
        for t in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 3) % 23) - 11) / 32.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 37) % 512) - 256) / 64.0) for e in range(experts)]
    ids, weights = [], []
    for token, row in enumerate(inputs):
        if token < active:
            logits = [
                f32(sum(row[k] * router[e][k] for k in range(width)))
                for e in range(experts)
            ]
            case_ids, case_weights = selection(logits, bias, topk, scale)
            ids.extend(case_ids)
            weights.extend(case_weights)
        else:
            ids.extend([0] * topk)
            weights.extend([0.0] * topk)
    append_case(
        "gfx908.routing_batch6_cluster_segments",
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        [active, 0, 0],
        ids,
        weights,
    )

    # Single-segment six-token cluster path with an inactive tail slot.
    tokens, experts, width, topk = 5, 512, 512, 10
    inputs = [
        [f32((((k * 5 + t * 3) % 17) - 8) / 32.0) for k in range(width)]
        for t in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 3) % 23) - 11) / 32.0) for k in range(width)]
        for e in range(experts)
    ]
    bias = [f32((((e * 37) % 512) - 256) / 64.0) for e in range(experts)]
    ids, weights = [], []
    for row in inputs:
        logits = [
            f32(sum(row[k] * router[e][k] for k in range(width)))
            for e in range(experts)
        ]
        case_ids, case_weights = selection(logits, bias, topk, scale)
        ids.extend(case_ids)
        weights.extend(case_weights)
    append_case(
        "gfx908.routing_batch6_cluster_single",
        tokens,
        experts,
        width,
        topk,
        scale,
        inputs,
        router,
        bias,
        [tokens, 0, 0],
        ids,
        weights,
    )
    return lines


def probe_kernel(name, projection):
    """One token per 512-thread workgroup, as in the production fused kernel."""
    return f"""kernel.def @{name}(%rows: index) {{
  %one = index.constant 1 : index
  %threads = index.constant 512 : index
  kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%tokens_arg: index, %experts_arg: index, %width_arg: index, %input: buffer, %router: buffer, %logits: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 512)] : index
  %row = kernel.workgroup.id<x> : index
  %token = index.assume %row [lt(%row, %tokens)] : index
  %experts = index.assume %experts_arg [range(%experts_arg, 32, 512), multiple_of(%experts_arg, 32)] : index
  %width = index.assume %width_arg [range(%width_arg, 512, 8192), multiple_of(%width_arg, 32)] : index
  %word = index.constant 4 : offset
  %bytes = index.scale %experts, %word : index, offset -> offset
  %base = index.constant 0 : offset
  %lg = buffer.alloca<workgroup> align(16) %bytes : buffer
  func.call @{projection}(%tokens, %token, %experts, %width, %input, %router, %lg) : (index, index, index, index, buffer, buffer, buffer)
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %local = buffer.view %lg[%base] : buffer -> view<[%experts]xf32>
  %out = buffer.view %logits[%base] : buffer -> view<[%tokens]x[%experts]xf32>
  %thread = kernel.workitem.id<x> : index
  %size = kernel.workgroup.size<x> : index
  scf.for %expert = [%thread to %experts step %size] {{
    %value = view.load %local[%expert] : view<[%experts]xf32> -> f32
    view.store %value, %out[%token, %expert] : f32, view<[%tokens]x[%experts]xf32>
  }}
  kernel.return
}}
"""


def pair_probe_kernel(name):
    """Two tokens per 512-thread workgroup: stage both activation rows in
    workgroup storage, as the production pair kernel does, then project."""
    return f"""kernel.def @{name}(%tiles: index) {{
  %one = index.constant 1 : index
  %threads = index.constant 512 : index
  kernel.launch.config workgroups(%tiles, %one, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%tokens_arg: index, %experts_arg: index, %width_arg: index, %input: buffer, %router: buffer, %logits: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 512)] : index
  %tile = kernel.workgroup.id<x> : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %experts = index.assume %experts_arg [range(%experts_arg, 32, 512), multiple_of(%experts_arg, 32)] : index
  %width = index.assume %width_arg [range(%width_arg, 512, 4096), multiple_of(%width_arg, 32)] : index
  %word = index.constant 4 : offset
  %base = index.constant 0 : offset
  %two_width = index.mul %c2, %width : index
  %row_bytes = index.scale %two_width, %word : index, offset -> offset
  %lg_bytes = index.scale %experts, %word : index, offset -> offset
  %rows = buffer.alloca<workgroup> align(16) %row_bytes : buffer
  %lg0 = buffer.alloca<workgroup> align(16) %lg_bytes : buffer
  %lg1 = buffer.alloca<workgroup> align(16) %lg_bytes : buffer
  %tile_base = index.mul %tile, %c2 : index
  %token0_raw = index.add %tile_base, %c0 : index
  %token1_raw = index.add %tile_base, %c1 : index
  %token0 = index.assume %token0_raw [lt(%token0_raw, %tokens)] : index
  %second = index.cmp ult, %token1_raw, %tokens : index
  %token1 = index.assume %token1_raw [range(%token1_raw, 0, 511)] : index
  %xg = buffer.view %input[%base] : buffer -> view<[%tokens]x[%width]xf32>
  %xs = buffer.view %rows[%base] : buffer -> view<2x[%width]xf32>
  %zero_f = scalar.constant 0.0 : f32
  %thread = kernel.workitem.id<x> : index
  %size = kernel.workgroup.size<x> : index
  scf.for %k = [%thread to %width step %size] {{
    %v0 = view.load %xg[%token0, %k] : view<[%tokens]x[%width]xf32> -> f32
    view.store %v0, %xs[%c0, %k] : f32, view<2x[%width]xf32>
    scf.if %second {{
      %v1 = view.load %xg[%token1, %k] : view<[%tokens]x[%width]xf32> -> f32
      view.store %v1, %xs[%c1, %k] : f32, view<2x[%width]xf32>
    }} else {{
      view.store %zero_f, %xs[%c1, %k] : f32, view<2x[%width]xf32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  func.call @llm.routing.project_f32_token_pair(%experts, %width, %rows, %router, %lg0, %lg1) : (index, index, buffer, buffer, buffer, buffer)
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = buffer.view %lg0[%base] : buffer -> view<[%experts]xf32>
  %second_logits = buffer.view %lg1[%base] : buffer -> view<[%experts]xf32>
  %out = buffer.view %logits[%base] : buffer -> view<[%tokens]x[%experts]xf32>
  scf.for %expert = [%thread to %experts step %size] {{
    %a = view.load %first[%expert] : view<[%experts]xf32> -> f32
    view.store %a, %out[%token0, %expert] : f32, view<[%tokens]x[%experts]xf32>
    scf.if %second {{
      %b = view.load %second_logits[%expert] : view<[%experts]xf32> -> f32
      view.store %b, %out[%token1, %expert] : f32, view<[%tokens]x[%experts]xf32>
    }}
  }}
  kernel.return
}}
"""


def mantissa_words(count, seed):
    """f32 bit patterns in [-2, -1] union [1, 2) with every mantissa bit varying."""
    state = seed & ((1 << 64) - 1)
    words = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        word = state >> 32
        sign = (word >> 24) & 1
        exponent = 127 + ((word >> 25) & 1)
        words.append((sign << 31) | (exponent << 23) | (word & 0x7FFFFF))
    return words


def pack_words(words):
    return struct.pack("<%dI" % len(words), *words)


def order_sensitive(input_words, router_words, width):
    """True when two f32 summation orders of the first logit disagree."""
    inputs = struct.unpack("<%df" % width, pack_words(input_words))
    router = struct.unpack("<%df" % width, pack_words(router_words))
    sequential = 0.0
    for k in range(width):
        sequential = f32(sequential + f32(inputs[k] * router[k]))
    partials = []
    for lane in range(64):
        partial = 0.0
        for group in range(lane, width // 32, 64):
            for element in range(32):
                k = group * 32 + element
                partial = f32(partial + f32(inputs[k] * router[k]))
        partials.append(partial)
    while len(partials) > 1:
        partials = [
            f32(partials[i] + partials[i + 1]) for i in range(0, len(partials), 2)
        ]
    return sequential != partials[0]


def wide_projection_checks(prep):
    one = "gfx908.routing_probe.one"
    pair = "gfx908.routing_probe.pair"
    equal = "gfx908.routing_probe.equal"
    lines = [
        "func.decl @llm.routing.project_f32_expert_tail(%tokens: index, %token: index, %experts: index, %width: index, %input: buffer, %router: buffer, %logits: buffer)\n",
        "func.decl @llm.routing.project_f32_token_pair(%experts: index, %width: index, %rows: buffer, %router: buffer, %logits0: buffer, %logits1: buffer)\n",
        probe_kernel(one, "llm.routing.project_f32_expert_tail"),
        pair_probe_kernel(pair),
        prep.bitwise_equal_kernel(equal),
    ]

    # Exact host reference for the two-token projection at a 512-expert bank
    # and the NemoChonk router width. Dyadic products and partial sums are
    # exact in f32, so the expected logit does not depend on the summation
    # order.
    tokens, experts, width = 4, 512, 3072
    inputs = [
        [f32((((k * 3) % 11) - 5) / 8.0) for k in range(width)] for _ in range(tokens)
    ]
    router = [
        [f32((((k * 7 + e * 5) % 13) - 6) / 8.0) for k in range(width)]
        for e in range(experts)
    ]
    logits = [
        f32(sum(x[k] * router[e][k] for k in range(width)))
        for x in inputs
        for e in range(experts)
    ]
    lines.append(
        prep.scenario(
            "gfx908.routing_wide_projection_reference",
            [
                ("input", "f32", tokens * width, -777.0),
                ("router", "f32", experts * width, -777.0),
                ("logits", "f32", tokens * experts, -777.0),
            ],
            {
                "input": prep.bytes_of([v for row in inputs for v in row], "f"),
                "router": prep.bytes_of([v for row in router for v in row], "f"),
            },
            {"logits": prep.bytes_of(logits, "f")},
            "  %tokens = index.constant 4 : index\n"
            "  %tiles = index.constant 2 : index\n"
            "  %experts = index.constant 512 : index\n"
            "  %width = index.constant 3072 : index\n"
            f"  kernel.launch @{pair}[%tiles](%tokens, %experts, %width, %input, %router, %logits) : [index](index, index, index, buffer, buffer, buffer)\n",
        )
    )

    # Production geometry, a bank that is not a multiple of 64 experts with a
    # single full group iteration, and a width where only 16 lanes carry work.
    # The odd token counts leave the last tile with a single token.
    shapes = [(512, 512, 3072), (5, 288, 2048), (3, 512, 512)]
    for index, (tokens, experts, width) in enumerate(shapes):
        seed = 0x5EED + 16 * index
        input_words = mantissa_words(tokens * width, seed)
        router_words = mantissa_words(experts * width, seed + 1)
        assert order_sensitive(input_words[:width], router_words[:width], width), (
            "witness logits do not expose a changed dot-product order",
            tokens,
            experts,
            width,
        )
        payload = tokens * experts * 4
        lines.append(
            prep.scenario(
                f"gfx908.routing_wide_projection_pair_{tokens}x{experts}x{width}",
                [
                    ("input", "f32", tokens * width, -777.0),
                    ("router", "f32", experts * width, -777.0),
                    ("paired", "f32", tokens * experts, -777.0),
                    ("single", "f32", tokens * experts, -777.0),
                    ("flags", "i32", 256, -99),
                ],
                {"input": pack_words(input_words), "router": pack_words(router_words)},
                {"flags": prep.bytes_of([1] * 256, "i")},
                f"  %tokens = index.constant {tokens} : index\n"
                f"  %tiles = index.constant {(tokens + 1) // 2} : index\n"
                f"  %experts = index.constant {experts} : index\n"
                f"  %width = index.constant {width} : index\n"
                f"  %payload = index.constant {payload} : index\n"
                f"  kernel.launch @{one}[%tokens](%tokens, %experts, %width, %input, %router, %single) : [index](index, index, index, buffer, buffer, buffer)\n"
                f"  kernel.launch @{pair}[%tiles](%tokens, %experts, %width, %input, %router, %paired) : [index](index, index, index, buffer, buffer, buffer)\n"
                f"  kernel.launch @{equal}[%payload](%payload, %paired, %single, %flags) : [index](index, buffer, buffer, buffer)\n",
                unchecked=("paired", "single"),
            )
        )
    return lines


def mxfp4_row(width, channel, operand):
    table = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
    wire, values = bytearray(), []
    for block in range(width // 32):
        exponent = 116 + (block + operand) % 3
        codes = [(i * 3 + block + channel * 5 + operand) % 16 for i in range(32)]
        wire.append(exponent)
        wire.extend(codes[i] | (codes[i + 16] << 4) for i in range(16))
        values.extend(table[q] * 2.0 ** (exponent - 128) for q in codes)
    return bytes(wire), values


def experts_file(prep):
    G, M, K, N, T, X = 64, 64, 96, 320, 1, 1
    row_bytes = (K // 32) * 17
    gate, up = bytearray(), bytearray()
    gate_columns, up_columns = [], []
    for column in range(N):
        gate_wire, gate_values = mxfp4_row(K, column, 0)
        up_wire, up_values = mxfp4_row(K, column, 1)
        gate.extend(gate_wire)
        up.extend(up_wire)
        gate_columns.append(gate_values)
        up_columns.append(up_values)
    assert len(gate) == N * row_bytes
    inputs = [
        [((k * 5 + row * 3) % 17 - 8) / 8.0 for k in range(K)] for row in range(G)
    ]
    factors = [[1.0, (0.5, 1.0, 2.0)[row % 3]] for row in range(G)]
    output = []
    for row in range(G):
        inverse = f32(factors[row][1])
        for column in range(N):
            acc = 0.0
            for k in range(K):
                acc = f32(acc + f32(f32(inputs[row][k]) * f32(gate_columns[column][k])))
            output.append(f32(acc * inverse))
    lines = [
        "template.decl @llm.ffn.grouped_generic.launch("
        "%G: index, %M: index, %K: index, %N: index, %X: index, %T: index, %Q: index, %R: index, %GB: index, %UB: index, %tag: index, %up_tag: index, %kind: index, "
        "%tiles: view<[%Q]xi32>, %map: view<[%G]xi32>, %input: view<[%R]x[%K]xf16>, %factors: view<[%R]x2xf32>, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: view<[%G]x[%N]xf32>)\n"
        "template.decl @llm.ffn.grouped_generic.launch_large("
        "%G: index, %M: index, %K: index, %N: index, %X: index, %T: index, %Q: index, %R: index, %GB: index, %UB: index, %tag: index, %up_tag: index, %kind: index, %minimum: index, "
        "%selection_count: view<3xi32>, %clip: i1, %occupied: view<1xi32>, %tiles: view<[%Q]xi32>, %map: view<[%G]xi32>, %input: view<[%R]x[%K]xf16>, %factors: view<[%R]x2xf32>, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: view<[%G]x[%N]xf32>, %activation_limit: f32)\n"
    ]
    weight_bytes = N * row_bytes
    command = f"""  %G = index.constant {G} : index
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %N = index.constant {N} : index
  %X = index.constant {X} : index
  %T = index.constant {T} : index
  %Q = index.constant 1 : index
  %R = index.constant {G} : index
  %GB = index.constant {weight_bytes} : index
  %UB = index.constant {weight_bytes} : index
  %tag = index.constant 39 : index
  %kind = index.constant 0 : index
  %origin = index.constant 0 : offset
  %tiles_view = buffer.view %tiles[%origin] : buffer -> view<1xi32>
  %map_view = buffer.view %map[%origin] : buffer -> view<{G}xi32>
  %input_view = buffer.view %input[%origin] : buffer -> view<{G}x{K}xf16>
  %factors_view = buffer.view %factors[%origin] : buffer -> view<{G}x2xf32>
  %gate_view = buffer.view %gate[%origin] : buffer -> view<{weight_bytes}xi8>
  %up_view = buffer.view %up[%origin] : buffer -> view<{weight_bytes}xi8>
  %output_view = buffer.view %output[%origin] : buffer -> view<{G}x{N}xf32>
  template.apply<@llm.ffn.grouped_generic.launch>(%G, %M, %K, %N, %X, %T, %Q, %R, %GB, %UB, %tag, %tag, %kind, %tiles_view, %map_view, %input_view, %factors_view, %gate_view, %up_view, %output_view) : (index, index, index, index, index, index, index, index, index, index, index, index, index, view<1xi32>, view<{G}xi32>, view<{G}x{K}xf16>, view<{G}x2xf32>, view<{weight_bytes}xi8>, view<{weight_bytes}xi8>, view<{G}x{N}xf32>)
"""
    lines.append(
        prep.scenario(
            "gfx908.mxfp4_small_geometry",
            [
                ("tiles", "i32", 1, -99),
                ("map", "i32", G, -99),
                ("input", "f16", G * K, -777.0),
                ("factors", "f32", G * 2, -777.0),
                ("gate", "i8", weight_bytes, 99),
                ("up", "i8", weight_bytes, 99),
                ("output", "f32", G * N, -991.0),
            ],
            {
                "tiles": prep.bytes_of([0], "i"),
                "map": prep.bytes_of(list(range(G)), "i"),
                "input": prep.bytes_of([v for row in inputs for v in row], "e"),
                "factors": prep.bytes_of([v for row in factors for v in row], "f"),
                "gate": bytes(gate),
                "up": bytes(up),
            },
            {"output": prep.bytes_of(output, "f")},
            command,
            approximate=("output",),
            tolerances={"output": (1e-5, 1e-5)},
        )
    )
    # Wave64 cooperative provider path: kind 5 is the ReLU2 up projection, whose
    # token-indexed input has M rows rather than G grouped rows.
    M_wave, T_wave = 16, 1
    wave_inputs = inputs[:M_wave]
    wave_factors = factors[:M_wave]
    wave_map = [row % M_wave for row in range(G)]
    wave_output = []
    for row in range(G):
        src = wave_map[row]
        inverse = f32(wave_factors[src][1])
        for column in range(N):
            acc = 0.0
            for k in range(K):
                acc = f32(
                    acc + f32(f32(wave_inputs[src][k]) * f32(gate_columns[column][k]))
                )
            wave_output.append(f32(acc * inverse))
    wave_command = f"""  %G = index.constant {G} : index
  %M = index.constant {M_wave} : index
  %K = index.constant {K} : index
  %N = index.constant {N} : index
  %X = index.constant {X} : index
  %T = index.constant {T_wave} : index
  %Q = index.constant 1 : index
  %R = index.constant {M_wave} : index
  %GB = index.constant {weight_bytes} : index
  %UB = index.constant {weight_bytes} : index
  %tag = index.constant 39 : index
  %kind = index.constant 5 : index
  %minimum = index.constant 0 : index
  %origin = index.constant 0 : offset
  %limit = scalar.constant 0.0 : f32
  %clip = scalar.constant false : i1
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %occupied_view = buffer.view %occupied[%origin] : buffer -> view<1xi32>
  %tiles_view = buffer.view %tiles[%origin] : buffer -> view<1xi32>
  %map_view = buffer.view %map[%origin] : buffer -> view<{G}xi32>
  %input_view = buffer.view %input[%origin] : buffer -> view<{M_wave}x{K}xf16>
  %factors_view = buffer.view %factors[%origin] : buffer -> view<{M_wave}x2xf32>
  %gate_view = buffer.view %gate[%origin] : buffer -> view<{weight_bytes}xi8>
  %up_view = buffer.view %up[%origin] : buffer -> view<{weight_bytes}xi8>
  %output_view = buffer.view %output[%origin] : buffer -> view<{G}x{N}xf32>
  template.apply<@llm.ffn.grouped_generic.launch_large>(%G, %M, %K, %N, %X, %T, %Q, %R, %GB, %UB, %tag, %tag, %kind, %minimum, %count_view, %clip, %occupied_view, %tiles_view, %map_view, %input_view, %factors_view, %gate_view, %up_view, %output_view, %limit) : (index, index, index, index, index, index, index, index, index, index, index, index, index, index, view<3xi32>, i1, view<1xi32>, view<1xi32>, view<{G}xi32>, view<{M_wave}x{K}xf16>, view<{M_wave}x2xf32>, view<{weight_bytes}xi8>, view<{weight_bytes}xi8>, view<{G}x{N}xf32>, f32)
"""
    lines.append(
        prep.scenario(
            "gfx908.mxfp4_small_geometry_wave64",
            [
                ("count", "i32", 3, -99),
                ("occupied", "i32", 1, -99),
                ("tiles", "i32", 1, -99),
                ("map", "i32", G, -99),
                ("input", "f16", M_wave * K, -777.0),
                ("factors", "f32", M_wave * 2, -777.0),
                ("gate", "i8", weight_bytes, 99),
                ("up", "i8", weight_bytes, 99),
                ("output", "f32", G * N, -991.0),
            ],
            {
                "count": prep.bytes_of([0, 0, 0], "i"),
                "occupied": prep.bytes_of([0], "i"),
                "tiles": prep.bytes_of([0], "i"),
                "map": prep.bytes_of(wave_map, "i"),
                "input": prep.bytes_of([v for row in wave_inputs for v in row], "e"),
                "factors": prep.bytes_of([v for row in wave_factors for v in row], "f"),
                "gate": bytes(gate),
                "up": bytes(up),
            },
            {"output": prep.bytes_of(wave_output, "f")},
            wave_command,
            approximate=("output",),
            tolerances={"output": (1e-5, 1e-5)},
        )
    )
    # Direct regression for the fused latent-expert weighted combine used by
    # Mistral5 latent_relu2_selected on gfx908: read grouped rows through the
    # forward map in slot order, emit zero for an inactive token.
    C_latent, G_latent, L_latent, T_latent = 2, 64, 16, 3
    assignments = C_latent * T_latent
    forward = [5, 17, 63, 0, -1, 30]
    forward_left = forward[:assignments]
    weights = [
        (row * 7 + slot + 1) / 32.0
        for row in range(C_latent)
        for slot in range(T_latent)
    ]
    grouped = [
        ((row * 13 + ch * 3) % 29 - 14) / 8.0
        for row in range(G_latent)
        for ch in range(L_latent)
    ]
    latent_output = []
    for row in range(C_latent):
        for ch in range(L_latent):
            if row >= 1:
                latent_output.append(0.0)
                continue
            acc = 0.0
            for slot in range(T_latent):
                group = forward_left[row * T_latent + slot]
                if 0 <= group < G_latent:
                    acc += (
                        weights[row * T_latent + slot] * grouped[group * L_latent + ch]
                    )
            latent_output.append(f32(acc))
    lines.insert(
        0,
        "kernel.decl @llm.ffn.latent_grouped_weighted_topk(%C: index, %G: index, %L: index, %T: index) launch(%C_arg: index, %G_arg: index, %L_arg: index, %T_arg: index, %count: buffer, %forward: buffer, %grouped: buffer, %weights: buffer, %output: buffer)\n",
    )
    latent_command = f"""  %C = index.constant {C_latent} : index
  %G = index.constant {G_latent} : index
  %L = index.constant {L_latent} : index
  %T = index.constant {T_latent} : index
  kernel.launch @llm.ffn.latent_grouped_weighted_topk[%C, %G, %L, %T](%C, %G, %L, %T, %count, %forward, %grouped, %weights, %output) : [index, index, index, index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)
"""
    lines.append(
        prep.scenario(
            "gfx908.latent_grouped_weighted_topk",
            [
                ("count", "i32", 3, -99),
                ("forward", "i32", assignments, -99),
                ("grouped", "f32", G_latent * L_latent, -777.0),
                ("weights", "f32", assignments, -777.0),
                ("output", "f32", C_latent * L_latent, -991.0),
            ],
            {
                "count": prep.bytes_of([1, 0, 0], "i"),
                "forward": prep.bytes_of(forward_left, "i"),
                "grouped": prep.bytes_of(grouped, "f"),
                "weights": prep.bytes_of(weights, "f"),
            },
            {"output": prep.bytes_of(latent_output, "f")},
            latent_command,
            approximate=("output",),
            tolerances={"output": (2e-5, 2e-5)},
        )
    )
    # Direct regression for the opt-in sampler: top_k=1 forces the unique
    # maximum despite stochastic state, confirming the control record decode,
    # temperature scaling, top-p/top-k threshold and token publication.
    sampler_words = [0] * (2064 // 4)
    sampler_words[16 // 4] = 0  # descriptor position used as RNG nonce.
    sampler_words[1804 // 4 + 0] = struct.unpack("<I", struct.pack("<f", 0.8))[0]
    sampler_words[1804 // 4 + 1] = struct.unpack("<I", struct.pack("<f", 0.9))[0]
    sampler_words[1804 // 4 + 2] = 1  # top_k
    sampler_words[1804 // 4 + 3] = 0  # min_p
    sampler_words[1804 // 4 + 4] = 1  # seed
    sampler_words[1804 // 4 + 7] = 1  # sampling enabled
    sampler_logits = [-4.0] * 32
    sampler_logits[7] = 2.0
    sampler_logits[11] = 1.5
    lines.insert(
        0,
        "kernel.decl @llm.output.sample_logits_f32(%vocab: index) launch(%vocab_arg: index, %logits: buffer, %control: buffer, %token: buffer)\n",
    )
    lines.append(
        prep.scenario(
            "gfx908.sample_logits_top1",
            [
                ("logits", "f32", 32, -7.0),
                ("control", "i32", len(sampler_words), -99),
                ("token", "i32", 1, -99),
            ],
            {
                "logits": prep.bytes_of(sampler_logits, "f"),
                "control": prep.bytes_of(sampler_words, "i"),
            },
            {"token": prep.bytes_of([7], "i")},
            "  %V = index.constant 32 : index\n"
            "  kernel.launch @llm.output.sample_logits_f32[%V](%V, %logits, %control, %token) : [index](index, buffer, buffer, buffer)\n",
        )
    )
    # Recipe-sampling execution: nonzero temperature, top_p=0.95 and top_k=20
    # select the overwhelming-probability token independent of RNG reduction
    # order, covering the recipe policy rather than the top-1 shortcut.
    recipe_words = [0] * (2064 // 4)
    recipe_words[4] = 0  # descriptor position used as RNG nonce
    recipe_words[1804 // 4 + 0] = struct.unpack("<I", struct.pack("<f", 1.0))[0]
    recipe_words[1804 // 4 + 1] = struct.unpack("<I", struct.pack("<f", 0.95))[0]
    recipe_words[1804 // 4 + 2] = 20  # top_k
    recipe_words[1804 // 4 + 3] = 0  # min_p
    recipe_words[1804 // 4 + 4] = 7  # seed
    recipe_words[1804 // 4 + 7] = 1  # sampling enabled
    recipe_logits = [-4.0] * 32
    recipe_logits[9] = 30.0
    lines.append(
        prep.scenario(
            "gfx908.sample_logits_recipe",
            [
                ("logits", "f32", 32, -7.0),
                ("control", "i32", len(recipe_words), -99),
                ("token", "i32", 1, -99),
            ],
            {
                "logits": prep.bytes_of(recipe_logits, "f"),
                "control": prep.bytes_of(recipe_words, "i"),
            },
            {"token": prep.bytes_of([9], "i")},
            "  %V = index.constant 32 : index\n"
            "  kernel.launch @llm.output.sample_logits_f32[%V](%V, %logits, %control, %token) : [index](index, buffer, buffer, buffer)\n",
        )
    )
    # Greedy MTP/speculative acceptance-vector execution scenario.
    mtp_rows, mtp_candidates = 3, 4
    mtp_target = [
        10,
        20,
        99,
        41,
        99,
        9,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        10,
        11,
    ]
    mtp_drafts = [
        10,
        20,
        30,
        40,
        1,
        2,
        3,
        4,
        7,
        8,
        9,
        10,
    ]
    mtp_counts = [2, 0, 4]
    mtp_tokens = [
        10,
        20,
        99,
        -99,
        -99,
        9,
        -99,
        -99,
        -99,
        -99,
        7,
        8,
        9,
        10,
        11,
    ]
    mtp_offsets = [0, 5, 10]
    lines.insert(
        0,
        "kernel.decl @mistral5.accept_greedy_vector(%rows: index, %candidates: index) launch(%rows_arg: index, %candidates_arg: index, %target: buffer, %drafts: buffer, %accepted_count: buffer, %accepted_tokens: buffer, %accepted_offsets: buffer)\n",
    )
    lines.append(
        prep.scenario(
            "gfx908.mtp_accept_vector",
            [
                ("target", "i32", mtp_rows * (mtp_candidates + 1), -99),
                ("drafts", "i32", mtp_rows * mtp_candidates, -99),
                ("count", "i32", mtp_rows, -99),
                ("tokens", "i32", mtp_rows * (mtp_candidates + 1), -99),
                ("offsets", "i32", mtp_rows, -99),
            ],
            {
                "target": prep.bytes_of(mtp_target, "i"),
                "drafts": prep.bytes_of(mtp_drafts, "i"),
            },
            {
                "count": prep.bytes_of(mtp_counts, "i"),
                "tokens": prep.bytes_of(mtp_tokens, "i"),
                "offsets": prep.bytes_of(mtp_offsets, "i"),
            },
            "  %R = index.constant 3 : index\n"
            "  %K = index.constant 4 : index\n"
            "  kernel.launch @mistral5.accept_greedy_vector[%R, %K](%R, %K, %target, %drafts, %count, %tokens, %offsets) : [index, index](index, index, buffer, buffer, buffer, buffer, buffer)\n",
        )
    )
    # Drafter proposal stage body: one anchor token per row expanded into the
    # draft-depth candidate slots consumed by the acceptance-vector kernel.
    prop_rows, prop_drafts = 2, 3
    prop_anchor = [11, 7]
    prop_out = [11, 11, 11, 7, 7, 7]
    lines.insert(
        0,
        "kernel.decl @mistral5.propose_repeat_anchor(%rows: index, %drafts: index) launch(%rows_arg: index, %drafts_arg: index, %anchor: buffer, %drafts_out: buffer)\n",
    )
    lines.append(
        prep.scenario(
            "gfx908.mtp_propose_repeat",
            [
                ("anchor", "i32", prop_rows, -99),
                ("drafts", "i32", prop_rows * prop_drafts, -99),
            ],
            {"anchor": prep.bytes_of(prop_anchor, "i")},
            {"drafts": prep.bytes_of(prop_out, "i")},
            "  %R = index.constant 2 : index\n"
            "  %D = index.constant 3 : index\n"
            "  kernel.launch @mistral5.propose_repeat_anchor[%R, %D](%R, %D, %anchor, %drafts) : [index, index](index, index, buffer, buffer)\n",
        )
    )
    # Combined proposal -> acceptance pipeline: repeat anchors 4 and 9 for
    # two draft positions, then verify against target predictions that accept
    # both tokens on row 0 and stop at the first draft on row 1.
    pipe_rows, pipe_drafts = 2, 2
    pipe_anchor = [4, 9]
    pipe_target = [4, 4, 99, 77, 80, 81]
    pipe_counts = [2, 0]
    pipe_tokens_expected = [4, 4, 99, 77, -99, -99]
    pipe_offsets = [0, 3]
    lines.append(
        prep.scenario(
            "gfx908.mtp_propose_accept_pipeline",
            [
                ("anchor", "i32", pipe_rows, -99),
                ("target", "i32", pipe_rows * (pipe_drafts + 1), -99),
                ("draft_cache", "i32", pipe_rows * pipe_drafts, -99),
                ("count", "i32", pipe_rows, -99),
                ("tokens", "i32", pipe_rows * (pipe_drafts + 1), -99),
                ("offsets", "i32", pipe_rows, -99),
            ],
            {
                "anchor": prep.bytes_of(pipe_anchor, "i"),
                "target": prep.bytes_of(pipe_target, "i"),
            },
            {
                "draft_cache": prep.bytes_of([4, 4, 9, 9], "i"),
                "count": prep.bytes_of(pipe_counts, "i"),
                "tokens": prep.bytes_of(pipe_tokens_expected, "i"),
                "offsets": prep.bytes_of(pipe_offsets, "i"),
            },
            "  %R = index.constant 2 : index\n"
            "  %D = index.constant 2 : index\n"
            "  kernel.launch @mistral5.propose_repeat_anchor[%R, %D](%R, %D, %anchor, %draft_cache) : [index, index](index, index, buffer, buffer)\n"
            "  kernel.launch @mistral5.accept_greedy_vector[%R, %D](%R, %D, %target, %draft_cache, %count, %tokens, %offsets) : [index, index](index, index, buffer, buffer, buffer, buffer, buffer)\n",
        )
    )
    # Mistral5 verification packet transactions: prepare builds the shadow row
    # table and candidate sequence, replay_plan applies credit truncation,
    # publishes host results and restores the committed replay row origin.
    words = lambda n, value: [value] * n
    epoch = words(516, -77)
    epoch[0], epoch[1], epoch[2] = 4, 1, 1
    epoch[3], epoch[4], epoch[5], epoch[6], epoch[7] = 4, 17, 0, 2, -1
    epoch[388] = 2  # output credit
    epoch[515] = 99  # eos
    origins = words(128, -7)
    origins[16], origins[18], origins[20], origins[22] = 1000, 2000, 3000, 17
    origins[17] = origins[19] = origins[21] = origins[23] = 0
    tokens = words(16, -3)
    tokens[2] = 42
    committed = words(48, -4)
    committed[6], committed[7], committed[8] = 7, 8, 9
    local_rows = words(128, -9)
    local_rows[16], local_rows[18], local_rows[20], local_rows[22] = (
        1000,
        2000,
        3000,
        17,
    )
    local_rows[17] = local_rows[19] = local_rows[21] = local_rows[23] = 0
    seq_ids = words(16, -9)
    seq_ids[0], seq_ids[1], seq_ids[2], seq_ids[3] = 42, 7, 8, 9
    verify_meta = [4, 1, 1, 4, 17, 0, 2, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    pred_control = [1, 0, 0]
    replay_meta = [2, 1, 1, 2, 17, 0, 2, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    results = words(512, -9)
    for index in range(272):
        results[index] = 0
    results[0] = 1
    results[16], results[17] = 7, 8
    accepted_tokens = [7, 8, 9, 50] + words(12, -9)
    lines.insert(
        0,
        "kernel.decl @mistral5.verify_prepare() launch(%span_arg: index, %depth_arg: index, %shadow_origin: offset, %paged: i1, %epoch: buffer, %origins: buffer, %tokens: buffer, %committed: buffer, %verify_meta: buffer, %replay_meta: buffer, %local_rows: buffer, %seq_ids: buffer, %pred_control: buffer, %map_origin: offset, %map_words: index)\nkernel.decl @mistral5.verify_results_clear() launch(%results: buffer)\n",
    )
    lines.insert(
        0,
        "kernel.decl @mistral5.verify_replay_plan() launch(%span_arg: index, %depth_arg: index, %epoch: buffer, %origins: buffer, %accepted_count: buffer, %accepted_tokens: buffer, %results: buffer, %replay_meta: buffer, %local_rows: buffer)\n",
    )
    lines.append(
        prep.scenario(
            "gfx908.mtp_verify_transaction",
            [
                ("epoch", "i32", len(epoch), -77),
                ("origins", "i32", len(origins), -7),
                ("tokens", "i32", len(tokens), -3),
                ("committed", "i32", len(committed), -4),
                ("accepted_count", "i32", 1, -99),
                ("accepted_tokens", "i32", 16, -9),
                ("verify_meta", "i32", 16, -9),
                ("replay_meta", "i32", 16, -9),
                ("local_rows", "i32", 128, -9),
                ("seq_ids", "i32", 16, -9),
                ("pred_control", "i32", 3, -9),
                ("results", "i32", 512, -9),
            ],
            {
                "epoch": prep.bytes_of(epoch, "i"),
                "origins": prep.bytes_of(origins, "i"),
                "tokens": prep.bytes_of(tokens, "i"),
                "committed": prep.bytes_of(committed, "i"),
                "accepted_count": prep.bytes_of([2], "i"),
                "accepted_tokens": prep.bytes_of(accepted_tokens, "i"),
            },
            {
                "verify_meta": prep.bytes_of(verify_meta, "i"),
                "replay_meta": prep.bytes_of(replay_meta, "i"),
                "local_rows": prep.bytes_of(local_rows, "i"),
                "seq_ids": prep.bytes_of(seq_ids, "i"),
                "pred_control": prep.bytes_of(pred_control, "i"),
                "results": prep.bytes_of(results, "i"),
            },
            "  %X = index.constant 0 : index\n"
            "  %D = index.constant 3 : index\n"
            "  %S = index.constant 256 : offset\n"
            "  %M = index.constant 2048 : offset\n"
            "  %W = index.constant 8 : index\n"
            "  %P = scalar.constant false : i1\n"
            "  kernel.launch @mistral5.verify_results_clear(%results) : (buffer)\n"
            "  kernel.launch @mistral5.verify_prepare(%X, %D, %S, %P, %epoch, %origins, %tokens, %committed, %verify_meta, %replay_meta, %local_rows, %seq_ids, %pred_control, %M, %W) : (index, index, offset, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, index)\n"
            "  kernel.launch @mistral5.verify_replay_plan(%X, %D, %epoch, %origins, %accepted_count, %accepted_tokens, %results, %replay_meta, %local_rows) : (index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n",
        )
    )
    # EOS truncation: the same accepted tokens stop at the second emitted
    # token even though credit would allow all three candidates.
    eos_epoch = list(epoch)
    eos_epoch[388] = 4
    eos_epoch[515] = 8
    lines.append(
        prep.scenario(
            "gfx908.mtp_verify_eos_stop",
            [
                ("epoch", "i32", len(eos_epoch), -77),
                ("origins", "i32", len(origins), -7),
                ("tokens", "i32", len(tokens), -3),
                ("committed", "i32", len(committed), -4),
                ("accepted_count", "i32", 1, -99),
                ("accepted_tokens", "i32", 16, -9),
                ("verify_meta", "i32", 16, -9),
                ("replay_meta", "i32", 16, -9),
                ("local_rows", "i32", 128, -9),
                ("seq_ids", "i32", 16, -9),
                ("pred_control", "i32", 3, -9),
                ("results", "i32", 512, -9),
            ],
            {
                "epoch": prep.bytes_of(eos_epoch, "i"),
                "origins": prep.bytes_of(origins, "i"),
                "tokens": prep.bytes_of(tokens, "i"),
                "committed": prep.bytes_of(committed, "i"),
                "accepted_count": prep.bytes_of([2], "i"),
                "accepted_tokens": prep.bytes_of(accepted_tokens, "i"),
            },
            {
                "verify_meta": prep.bytes_of(verify_meta, "i"),
                "replay_meta": prep.bytes_of(replay_meta, "i"),
                "local_rows": prep.bytes_of(local_rows, "i"),
                "seq_ids": prep.bytes_of(seq_ids, "i"),
                "pred_control": prep.bytes_of(pred_control, "i"),
                "results": prep.bytes_of(results, "i"),
            },
            "  %X = index.constant 0 : index\n"
            "  %D = index.constant 3 : index\n"
            "  %S = index.constant 256 : offset\n"
            "  %M = index.constant 2048 : offset\n"
            "  %W = index.constant 8 : index\n"
            "  %P = scalar.constant false : i1\n"
            "  kernel.launch @mistral5.verify_results_clear(%results) : (buffer)\n"
            "  kernel.launch @mistral5.verify_prepare(%X, %D, %S, %P, %epoch, %origins, %tokens, %committed, %verify_meta, %replay_meta, %local_rows, %seq_ids, %pred_control, %M, %W) : (index, index, offset, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, index)\n"
            "  kernel.launch @mistral5.verify_replay_plan(%X, %D, %epoch, %origins, %accepted_count, %accepted_tokens, %results, %replay_meta, %local_rows) : (index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n",
        )
    )
    # Per-span verification stop truncation: stop token 8 ends the prefix at
    # the same boundary without EOS or credit pressure.
    stop_epoch = list(epoch)
    stop_epoch[388] = 4
    stop_epoch[515] = 99
    stop_epoch[83] = 1
    stop_epoch[84] = 8
    lines.append(
        prep.scenario(
            "gfx908.mtp_verify_span_stop",
            [
                ("epoch", "i32", len(stop_epoch), -77),
                ("origins", "i32", len(origins), -7),
                ("tokens", "i32", len(tokens), -3),
                ("committed", "i32", len(committed), -4),
                ("accepted_count", "i32", 1, -99),
                ("accepted_tokens", "i32", 16, -9),
                ("verify_meta", "i32", 16, -9),
                ("replay_meta", "i32", 16, -9),
                ("local_rows", "i32", 128, -9),
                ("seq_ids", "i32", 16, -9),
                ("pred_control", "i32", 3, -9),
                ("results", "i32", 512, -9),
            ],
            {
                "epoch": prep.bytes_of(stop_epoch, "i"),
                "origins": prep.bytes_of(origins, "i"),
                "tokens": prep.bytes_of(tokens, "i"),
                "committed": prep.bytes_of(committed, "i"),
                "accepted_count": prep.bytes_of([2], "i"),
                "accepted_tokens": prep.bytes_of(accepted_tokens, "i"),
            },
            {
                "verify_meta": prep.bytes_of(verify_meta, "i"),
                "replay_meta": prep.bytes_of(replay_meta, "i"),
                "local_rows": prep.bytes_of(local_rows, "i"),
                "seq_ids": prep.bytes_of(seq_ids, "i"),
                "pred_control": prep.bytes_of(pred_control, "i"),
                "results": prep.bytes_of(results, "i"),
            },
            "  %X = index.constant 0 : index\n"
            "  %D = index.constant 3 : index\n"
            "  %S = index.constant 256 : offset\n"
            "  %M = index.constant 2048 : offset\n"
            "  %W = index.constant 8 : index\n"
            "  %P = scalar.constant false : i1\n"
            "  kernel.launch @mistral5.verify_results_clear(%results) : (buffer)\n"
            "  kernel.launch @mistral5.verify_prepare(%X, %D, %S, %P, %epoch, %origins, %tokens, %committed, %verify_meta, %replay_meta, %local_rows, %seq_ids, %pred_control, %M, %W) : (index, index, offset, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, index)\n"
            "  kernel.launch @mistral5.verify_replay_plan(%X, %D, %epoch, %origins, %accepted_count, %accepted_tokens, %results, %replay_meta, %local_rows) : (index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n",
        )
    )
    # Second-span packet routing: descriptor, origin row, per-span option and
    # result row all address span 1 without disturbing span 0's entry.
    span1_epoch = list(epoch)
    span1_epoch[0] = 8
    span1_epoch[1] = 2
    span1_epoch[2] = 2
    span1_epoch[8], span1_epoch[9], span1_epoch[10] = 4, 9, 4
    span1_epoch[11], span1_epoch[12] = 3, -1
    span1_epoch[390] = 4
    span1_origins = list(origins)
    span1_origins[24], span1_origins[26] = 1000, 2000
    span1_origins[28], span1_origins[30] = 3000, 17
    span1_origins[25] = span1_origins[27] = span1_origins[29] = span1_origins[31] = 0
    span1_tokens = list(tokens)
    span1_tokens[3] = 55
    span1_committed = list(committed)
    span1_committed[9], span1_committed[10], span1_committed[11] = 7, 8, 9
    span1_local_rows = words(128, -9)
    span1_local_rows[24], span1_local_rows[26] = 1000, 2000
    span1_local_rows[28], span1_local_rows[30] = 3000, 9
    span1_local_rows[25] = span1_local_rows[27] = span1_local_rows[29] = (
        span1_local_rows[31]
    ) = 0
    span1_seq_ids = words(16, -9)
    span1_seq_ids[0], span1_seq_ids[1], span1_seq_ids[2], span1_seq_ids[3] = 55, 7, 8, 9
    span1_verify_meta = [4, 1, 1, 4, 9, 0, 3, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    span1_replay_meta = [3, 1, 1, 3, 9, 0, 3, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    span1_results = words(512, -9)
    for index in range(272):
        span1_results[index] = 0
    span1_results[1] = 2
    span1_results[32], span1_results[33], span1_results[34] = 7, 8, 9
    lines.append(
        prep.scenario(
            "gfx908.mtp_verify_second_span",
            [
                ("epoch", "i32", len(span1_epoch), -77),
                ("origins", "i32", len(span1_origins), -7),
                ("tokens", "i32", len(span1_tokens), -3),
                ("committed", "i32", len(span1_committed), -4),
                ("accepted_count", "i32", 1, -99),
                ("accepted_tokens", "i32", 16, -9),
                ("verify_meta", "i32", 16, -9),
                ("replay_meta", "i32", 16, -9),
                ("local_rows", "i32", 128, -9),
                ("seq_ids", "i32", 16, -9),
                ("pred_control", "i32", 3, -9),
                ("results", "i32", 512, -9),
            ],
            {
                "epoch": prep.bytes_of(span1_epoch, "i"),
                "origins": prep.bytes_of(span1_origins, "i"),
                "tokens": prep.bytes_of(span1_tokens, "i"),
                "committed": prep.bytes_of(span1_committed, "i"),
                "accepted_count": prep.bytes_of([2], "i"),
                "accepted_tokens": prep.bytes_of(accepted_tokens, "i"),
            },
            {
                "verify_meta": prep.bytes_of(span1_verify_meta, "i"),
                "replay_meta": prep.bytes_of(span1_replay_meta, "i"),
                "local_rows": prep.bytes_of(span1_local_rows, "i"),
                "seq_ids": prep.bytes_of(span1_seq_ids, "i"),
                "pred_control": prep.bytes_of(pred_control, "i"),
                "results": prep.bytes_of(span1_results, "i"),
            },
            "  %X = index.constant 1 : index\n"
            "  %D = index.constant 3 : index\n"
            "  %S = index.constant 256 : offset\n"
            "  %M = index.constant 2048 : offset\n"
            "  %W = index.constant 8 : index\n"
            "  %P = scalar.constant false : i1\n"
            "  kernel.launch @mistral5.verify_results_clear(%results) : (buffer)\n"
            "  kernel.launch @mistral5.verify_prepare(%X, %D, %S, %P, %epoch, %origins, %tokens, %committed, %verify_meta, %replay_meta, %local_rows, %seq_ids, %pred_control, %M, %W) : (index, index, offset, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, index)\n"
            "  kernel.launch @mistral5.verify_replay_plan(%X, %D, %epoch, %origins, %accepted_count, %accepted_tokens, %results, %replay_meta, %local_rows) : (index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n",
        )
    )
    lines.append(optimized_grouped_checks(prep))
    return "".join(lines)




def optimized_grouped_checks(prep):
    """Independent Python goldens for the gfx908 MXFP4 grouped GEMV/rows4 paths."""
    table = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)

    def bank(X, N, K, extreme=False, schedule=None, exponents=None):
        blocks = K // 32
        raw, values = bytearray(), []
        exterior = exponents or (113, 114, 121, 130, 140, 141, 127, 100)
        for e in range(X):
            per_expert = []
            for col in range(N):
                row = []
                for b in range(blocks):
                    if schedule is not None:
                        exponent = schedule(e, col, b)
                    elif extreme:
                        exponent = exterior[(e * 3 + col * 5 + b * 7) % len(exterior)]
                    else:
                        exponent = 120 + (e + col + b) % 3
                    codes = [((i * 3 + b + col * 5 + e * 7) % 16) for i in range(32)]
                    raw.append(exponent)
                    raw.extend(codes[i] | (codes[i + 16] << 4) for i in range(16))
                    row.extend(f32(table[q] * 2.0 ** (exponent - 128)) for q in codes)
                per_expert.append(row)
            values.append(per_expert)
        return bytes(raw), values

    lines = [
        "kernel.decl @llm.experts.prepare_relu2_half_large(%M: index, %R: index, %minimum: index, %selection_count: view<3xi32>, %clip: i1, %occupied: view<1xi32>) launch(%M_arg: index, %R_arg: index, %K: index, %T: index, %count: buffer, %map: buffer, %input: buffer, %scales: buffer, %output: buffer)\n",
        "template.decl @llm.ffn.latent_relu2_selected(%C: index, %D: index, %F: index, %X: index, %expert_offset: index, %T: index, %up_tag: index, %down_tag: index, %UB: index, %DB: index, %count: view<3xi32>, %input: view<[%C]x[%D]xf32>, %ids: view<[%C]x[%T]xi32>, %weights: view<[%C]x[%T]xf32>, %up: view<[%UB]xi8>, %down: view<[%DB]xi8>, %output: view<[%C]x[%D]xf32>)\n",
    ]

    def case(
        name,
        G,
        M,
        T,
        X,
        K,
        N,
        kind,
        tiles,
        rows,
        input_rows,
        factors,
        clip=False,
        occupied=None,
        extreme=False,
        schedule=None,
        exponents=None,
    ):
        weight, weights = bank(X, N, K, extreme, schedule, exponents)
        Q = G // 64
        row_map = [-1] * G
        for r, a in rows:
            row_map[r] = a
        token_input = kind in (4, 5)
        R = M if token_input else G
        out = [-991.0] * (G * N)
        oc = G if occupied is None else occupied
        for r, a in rows:
            if clip and (r // 64) * 64 >= oc:
                continue
            expert = tiles[r // 64]
            if not 0 <= expert < X:
                continue
            src = (a // T) if token_input else r
            inverse = f32(factors[src][1])
            for col in range(N):
                acc = 0.0
                for k in range(K):
                    acc += input_rows[src][k] * weights[expert][col][k]
                out[r * N + col] = f32(f32(acc) * inverse)
        command = f"""  %origin = index.constant 0 : offset
  %G = index.constant {G} : index
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %N = index.constant {N} : index
  %X = index.constant {X} : index
  %T = index.constant {T} : index
  %Q = index.constant {Q} : index
  %R = index.constant {R} : index
  %GB = index.constant {len(weight)} : index
  %UB = index.constant {len(weight)} : index
  %tag = index.constant 39 : index
  %kind = index.constant {kind} : index
  %minimum = index.constant 0 : index
  %clip = scalar.constant {str(clip).lower()} : i1
  %limit = scalar.constant 0.0 : f32
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %occupied_view = buffer.view %occupied[%origin] : buffer -> view<1xi32>
  %tiles_view = buffer.view %tiles[%origin] : buffer -> view<{Q}xi32>
  %map_view = buffer.view %map[%origin] : buffer -> view<{G}xi32>
  %input_view = buffer.view %input[%origin] : buffer -> view<{R}x{K}xf16>
  %factors_view = buffer.view %factors[%origin] : buffer -> view<{R}x2xf32>
  %gate_view = buffer.view %gate[%origin] : buffer -> view<{len(weight)}xi8>
  %up_view = buffer.view %up[%origin] : buffer -> view<{len(weight)}xi8>
  %output_view = buffer.view %output[%origin] : buffer -> view<{G}x{N}xf32>
  template.apply<@llm.ffn.grouped_generic.launch_large>(%G, %M, %K, %N, %X, %T, %Q, %R, %GB, %UB, %tag, %tag, %kind, %minimum, %count_view, %clip, %occupied_view, %tiles_view, %map_view, %input_view, %factors_view, %gate_view, %up_view, %output_view, %limit) : (index, index, index, index, index, index, index, index, index, index, index, index, index, index, view<3xi32>, i1, view<1xi32>, view<{Q}xi32>, view<{G}xi32>, view<{R}x{K}xf16>, view<{R}x2xf32>, view<{len(weight)}xi8>, view<{len(weight)}xi8>, view<{G}x{N}xf32>, f32)
"""
        lines.append(prep.scenario(
            name,
            [
                ("count", "i32", 3, -99), ("occupied", "i32", 1, -99),
                ("tiles", "i32", Q, -99), ("map", "i32", G, -99),
                ("input", "f16", R * K, -777.0), ("factors", "f32", R * 2, -777.0),
                ("gate", "i8", len(weight), 99), ("up", "i8", len(weight), 99),
                ("output", "f32", G * N, -991.0),
            ],
            {
                "count": prep.bytes_of([M, 0, 0], "i"),
                "occupied": prep.bytes_of([oc], "i"),
                "tiles": prep.bytes_of(tiles, "i"),
                "map": prep.bytes_of(row_map, "i"),
                "input": prep.bytes_of([v for row in input_rows for v in row], "e"),
                "factors": prep.bytes_of([v for row in factors for v in row], "f"),
                "gate": weight, "up": weight,
            },
            {"output": prep.bytes_of(out, "f")},
            command,
            approximate=("output",),
            tolerances={"output": (5e-4, 1e-3)},
        ))

    K, N, X, G, T, M = 96, 37, 8, 256, 4, 1
    case("gfx908.mxfp4_gemv_up", G, M, T, X, K, N, 5, [2, 5, 1, -1],
         [(0, 0), (64, 3), (128, 2)],
         [[((k * 5 + 3) % 17 - 8) / 8.0 for k in range(K)]],
         [[0.0, 0.5]])
    K, N, X, G, T, M = 128, 24, 4, 128, 4, 1
    case("gfx908.mxfp4_gemv_down", G, M, T, X, K, N, 0, [3, 1],
         [(0, 0), (1, 1), (64, 2)],
         [[((k * 3 + r * 7) % 13 - 6) / 4.0 for k in range(K)] for r in range(G)],
         [[1.0, (0.5, 1.0, 2.0, 1.0)[r % 4]] for r in range(G)],
         clip=True, occupied=64)
    K, N, X, G, T, M = 96, 37, 8, 128, 4, 3
    case("gfx908.mxfp4_rows4_up", G, M, T, X, K, N, 5, [2, 6],
         [(g * 64 + r, (g * 5 + r) % (M * T)) for g in range(2) for r in range(4 if g == 0 else 3)],
         [[((k * 7 + r * 5 + 1) % 19 - 9) / 8.0 for k in range(K)] for r in range(M)],
         [[1.0, 0.5], [1.0, 1.0], [1.0, 2.0]])
    K, N, X, G, T, M = 64, 19, 8, 128, 4, 5
    case("gfx908.mxfp4_rows4_down", G, M, T, X, K, N, 0, [4, 7],
         [(r, r % (M * T)) for r in range(7)],
         [[((k * 11 + r * 3 + 2) % 23 - 11) / 8.0 for k in range(K)] for r in range(G)],
         [[1.0, (0.25, 0.5, 1.0, 2.0, 4.0)[r % 5]] for r in range(G)],
         clip=True, occupied=64)
    K, N, X, G, T, M = 96, 37, 8, 128, 4, 17
    case(
        "gfx908.mxfp4_rows16_up",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [2, 6],
        [
            (r, (r * 3 + 5) % (M * T))
            for r in (0, 1, 16, 17, 18, 32, 33, 34, 48, 49, 64, 65, 80, 81)
        ],
        [[((k * 7 + r * 5 + 1) % 19 - 9) / 8.0 for k in range(K)] for r in range(M)],
        [[1.0, (0.5, 1.0, 2.0)[r % 3]] for r in range(M)],
    )
    K, N, X, G, T, M = 160, 24, 8, 128, 5, 18
    case(
        "gfx908.mxfp4_rows16_down",
        G,
        M,
        T,
        X,
        K,
        N,
        0,
        [4, 7],
        [
            (r, (r * 7 + 1) % (M * T))
            for r in (0, 1, 2, 16, 17, 18, 32, 33, 48, 49, 64, 65, 80, 96)
        ],
        [[((k * 11 + r * 3 + 2) % 23 - 11) / 8.0 for k in range(K)] for r in range(G)],
        [[1.0, (0.25, 0.5, 1.0, 2.0, 4.0)[r % 5]] for r in range(G)],
        clip=True,
        occupied=64,
    )
    K, N, X, G, T, M = 64, 37, 8, 128, 3, 19
    case(
        "gfx908.mxfp4_rows16_replay",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [5, -1],
        [
            (r, (r * 5 + 2) % (M * T))
            for r in (0, 1, 2, 3, 16, 17, 18, 32, 33, 34, 48, 49, 64, 65, 80)
        ],
        [[((k * 7 + r * 5 + 1) % 19 - 9) / 8.0 for k in range(K)] for r in range(M)],
        [[1.0, (0.5, 1.0, 2.0)[r % 3]] for r in range(M)],
        extreme=True,
    )

    def sparse_schedule(e, col, b):
        if col < 16:
            return 127
        if col < 32:
            return (100 if (col & 1) == 0 else 150) if b == (col % 8) else 127
        if col < 48:
            return (100 if (col & 1) == 0 else 150) if b in (0, 4 + col % 2) else 127
        return 100 if (b + col) % 2 == 0 else 150

    K, N, X, G, T, M = 256, 64, 8, 128, 4, 17
    case(
        "gfx908.mxfp4_rows16_replay_mix_up",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [2, 6],
        [
            (r, (r * 3 + 5) % (M * T))
            for r in (0, 1, 16, 17, 18, 32, 33, 34, 48, 49, 64, 65, 80, 81)
        ],
        [[((k * 7 + r * 5 + 1) % 19 - 9) / 8.0 for k in range(K)] for r in range(M)],
        [[1.0, (0.5, 1.0, 2.0)[r % 3]] for r in range(M)],
        schedule=sparse_schedule,
    )
    K, N, X, G, T, M = 320, 64, 8, 128, 5, 18
    case(
        "gfx908.mxfp4_rows16_replay_mix_down",
        G,
        M,
        T,
        X,
        K,
        N,
        0,
        [4, 7],
        [
            (r, (r * 7 + 1) % (M * T))
            for r in (0, 1, 2, 16, 17, 18, 32, 33, 48, 49, 64, 65, 80, 96)
        ],
        [[((k * 11 + r * 3 + 2) % 23 - 11) / 8.0 for k in range(K)] for r in range(G)],
        [[1.0, (0.25, 0.5, 1.0, 2.0, 4.0)[r % 5]] for r in range(G)],
        clip=True,
        occupied=64,
        schedule=sparse_schedule,
    )

    def realistic_schedule(e, col, b):
        # Mirrors the observed ep4r47c up-projection E8M0 distribution:
        # dense low-scale outlier columns (span <= 2), boundary columns that
        # mix 113 with normal 114/115, ordinary normal columns, and sparse
        # out-of-window blocks that must still replay.  Categories interleave
        # within each 16-column MFMA cohort so the epilogue handles shifted and
        # replayed columns in the same wave.
        if (col & 3) == 0:
            return 63 + ((e + col + b) % 3)
        if (col & 3) == 1:
            return 113 + ((e + col + b) % 3)
        if (col & 3) == 2:
            return 119 + ((e + col + b) % 3)
        if b == ((col + 1) % 10):
            return 100
        if b == ((col + 4) % 10):
            return 150
        return 127

    K, N, X, G, T, M = 320, 64, 8, 128, 4, 17
    case(
        "gfx908.mxfp4_rows16_realistic_up",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [2, 6],
        [
            (r, (r * 3 + 5) % (M * T))
            for r in (0, 1, 16, 17, 18, 32, 33, 34, 48, 49, 64, 65, 80, 81)
        ],
        [[((k * 7 + r * 5 + 1) % 19 - 9) / 8.0 for k in range(K)] for r in range(M)],
        [[1.0, (0.5, 1.0, 2.0)[r % 3]] for r in range(M)],
        schedule=realistic_schedule,
    )
    K, N, X, G, T, M = 320, 64, 8, 128, 5, 18
    case(
        "gfx908.mxfp4_rows16_realistic_down",
        G,
        M,
        T,
        X,
        K,
        N,
        0,
        [4, 7],
        [
            (r, (r * 7 + 1) % (M * T))
            for r in (0, 1, 2, 16, 17, 18, 32, 33, 48, 49, 64, 65, 80, 96)
        ],
        [[((k * 11 + r * 3 + 2) % 23 - 11) / 8.0 for k in range(K)] for r in range(G)],
        [[1.0, (0.25, 0.5, 1.0, 2.0, 4.0)[r % 5]] for r in range(G)],
        clip=True,
        occupied=64,
        schedule=realistic_schedule,
    )

    def wide_scan_schedule(e, col, b):
        return 150 if b in (0, 1, 64, 128) else 127

    K, N, X, G, T, M = 4128, 16, 1, 128, 1, 17
    case(
        "gfx908.mxfp4_rows16_scan_replay",
        G,
        M,
        T,
        X,
        K,
        N,
        0,
        [0, 0],
        [(0, 0), (1, 1), (16, 2), (17, 3), (64, 4), (80, 5)],
        [[((k * 11 + r * 3 + 2) % 23 - 11) / 8.0 for k in range(K)] for r in range(G)],
        [[1.0, (0.25, 0.5, 1.0, 2.0, 4.0)[r % 5]] for r in range(G)],
        schedule=wide_scan_schedule,
    )

    def relu2_golden(value):
        scaled = f32(f32(value) * 0.0625)
        bounded = f32(f32(math.tanh(scaled)) * 16.0)
        bits = struct.unpack("<I", struct.pack("<f", bounded))[0]
        high = (bits >> 16) & 0xFFFF
        tie = high & 1
        rounded = (bits + 0x7FFF + tie) & 0xFFFFFFFF
        finite = rounded >> 16
        absolute = bits & 0x7FFFFFFF
        nan = absolute > 0x7F800000
        packed = (high | 64) & 0xFFFF if nan else finite
        restored = struct.unpack("<f", struct.pack("<I", (packed << 16) & 0xFFFFFFFF))[
            0
        ]
        positive = max(f32(restored), 0.0)
        return f32(positive * positive)

    def scaled_f16_factors_golden(maximum):
        bits = struct.unpack("<I", struct.pack("<f", f32(maximum)))[0]
        biased = (bits >> 23) & 255
        unbiased = biased - 127
        raw = unbiased - 13
        exponent = min(max(raw, 0), 100)
        scale = struct.unpack("<f", struct.pack("<I", (127 - exponent) << 23))[0]
        inverse = struct.unpack("<f", struct.pack("<I", (127 + exponent) << 23))[0]
        return scale, inverse

    def prep_direct_scenario(
        name, G_, F_, M_, T_, occupied_, row_map_, input_values, exact
    ):
        # input_values has the full row-major [G_ x F_] f32 values.
        active_ = M_ * T_
        output_values = []
        factor_values = []
        for row in range(G_):
            if row >= occupied_:
                output_values.extend([-777.0] * F_)
                factor_values.extend([-55.0, -55.0])
            elif row_map_[row] >= 0 and row_map_[row] < active_:
                activated = []
                for col in range(F_):
                    v = input_values[row * F_ + col]
                    activated.append(
                        256.0
                        if exact and v in (1000.0, 3.0e38)
                        else (0.0 if exact else relu2_golden(v))
                    )
                maximum = max(activated) if activated else 0.0
                scale, inverse = scaled_f16_factors_golden(maximum)
                for value in activated:
                    scaled = f32(f32(value) * f32(scale))
                    output_values.append(
                        struct.unpack("<e", struct.pack("<e", scaled))[0]
                    )
                factor_values.extend([scale, inverse])
            else:
                output_values.extend([0.0] * F_)
                factor_values.extend([1.0, 1.0])
        command = f"""  %M = index.constant {M_} : index
  %G = index.constant {G_} : index
  %F = index.constant {F_} : index
  %T = index.constant {T_} : index
  %zero = index.constant 0 : index
  %yes = scalar.constant true : i1
  %origin = index.constant 0 : offset
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %occupied_view = buffer.view %occupied[%origin] : buffer -> view<1xi32>
  kernel.launch @llm.experts.prepare_relu2_half_large[%M, %G, %zero, %count_view, %yes, %occupied_view](%M, %G, %F, %T, %count_view, %map, %input, %scales, %output) : [index, index, index, view<3xi32>, i1, view<1xi32>](index, index, index, index, view<3xi32>, buffer, buffer, buffer, buffer)
"""
        buffers = [
            ("count", "i32", 3, -99),
            ("occupied", "i32", 1, -99),
            ("map", "i32", G_, -99),
            ("input", "f32", G_ * F_, -777.0),
            ("scales", "f32", G_ * 2, -55.0),
            ("output", "f16", G_ * F_, -777.0),
        ]
        inputs = {
            "count": prep.bytes_of([M_, 0, 0], "i"),
            "occupied": prep.bytes_of([occupied_], "i"),
            "map": prep.bytes_of(row_map_, "i"),
            "input": prep.bytes_of(input_values, "f"),
        }
        outputs = {
            "scales": prep.bytes_of(factor_values, "f"),
            "output": prep.bytes_of(output_values, "e"),
        }
        lines.append(
            prep.scenario(
                name,
                buffers,
                inputs,
                outputs,
                command,
                approximate=() if exact else ("output",),
                tolerances={"output": (0.05, 0.01)},
            )
        )

    G_r, F_r, M_r, T_r, occ_r = 192, 320, 17, 10, 128
    active_r = M_r * T_r
    map_exact = [-1] * G_r
    live_exact = [0, 1, 2, 3, 15, 16, 17, 31, 63, 64, 65, 66, 126, 127]
    for idx, row in enumerate(live_exact):
        map_exact[row] = (idx * 13) % active_r
    map_exact[0] = 0
    map_exact[127] = active_r - 1
    map_exact[4] = -1
    map_exact[5] = active_r
    map_exact[6] = active_r + 1
    map_exact[7] = -2
    for row in range(occ_r, G_r):
        map_exact[row] = 0 if row % 2 == 0 else active_r - 1
    exact_pattern = [1000.0, -1000.0, 3.0e38, -3.0e38, 0.0, -1.0, 1.0e-38, -1.0e-38]
    all_negative = [0.0, -1000.0, -3.0e38, -1.0, -1.0e-38, 0.0, -2.0, 0.0]
    input_exact = [-777.0] * (G_r * F_r)
    for row in live_exact:
        pat = all_negative if row == 127 else exact_pattern
        for col in range(F_r):
            input_exact[row * F_r + col] = pat[col % len(pat)]
    prep_direct_scenario(
        "gfx908.mxfp4_relu2_prepare_exact",
        G_r,
        F_r,
        M_r,
        T_r,
        occ_r,
        map_exact,
        input_exact,
        True,
    )

    map_mixed = [-1] * G_r
    live_mixed = [0, 1, 2, 17, 63, 64, 65, 126, 127]
    for idx, row in enumerate(live_mixed):
        map_mixed[row] = (idx * 19) % active_r
    map_mixed[3] = -1
    map_mixed[4] = active_r
    map_mixed[5] = active_r + 3
    for row in range(occ_r, G_r):
        map_mixed[row] = active_r - 1 if row % 2 else 0
    input_mixed = [-777.0] * (G_r * F_r)
    for row in live_mixed:
        for col in range(F_r):
            input_mixed[row * F_r + col] = ((row * 7 + col * 5) % 97 - 31) / 8.0
    prep_direct_scenario(
        "gfx908.mxfp4_relu2_prepare_mixed",
        G_r,
        F_r,
        M_r,
        T_r,
        occ_r,
        map_mixed,
        input_mixed,
        False,
    )

    # Provider-level witness: the grouped MXFP4 ReLU2 path must select the
    # fused prepare kernel and produce the exact saturated value for active
    # tokens while emitting zero for inactive tokens.
    C_p, D_p, F_p, X_p, T_p = 17, 256, 256, 16, 10
    block = bytes([127]) + bytes([0x11]) * 16
    bank_bytes = block * (X_p * F_p * (D_p // 32))
    up_p = bank_bytes
    down_p = bank_bytes
    UB_p = len(up_p)
    DB_p = len(down_p)
    provider_command = f"""  %C = index.constant {C_p} : index
  %D = index.constant {D_p} : index
  %F = index.constant {F_p} : index
  %X = index.constant {X_p} : index
  %E = index.constant 0 : index
  %T = index.constant {T_p} : index
  %tag = index.constant 39 : index
  %UB = index.constant {UB_p} : index
  %DB = index.constant {DB_p} : index
  %origin = index.constant 0 : offset
  %count_view = buffer.view %count[%origin] : buffer -> view<3xi32>
  %input_view = buffer.view %input[%origin] : buffer -> view<{C_p}x{D_p}xf32>
  %ids_view = buffer.view %ids[%origin] : buffer -> view<{C_p}x{T_p}xi32>
  %weights_view = buffer.view %weights[%origin] : buffer -> view<{C_p}x{T_p}xf32>
  %up_view = buffer.view %up[%origin] : buffer -> view<{UB_p}xi8>
  %down_view = buffer.view %down[%origin] : buffer -> view<{DB_p}xi8>
  %output_view = buffer.view %output[%origin] : buffer -> view<{C_p}x{D_p}xf32>
  template.apply<@llm.ffn.latent_relu2_selected>(%C, %D, %F, %X, %E, %T, %tag, %tag, %UB, %DB, %count_view, %input_view, %ids_view, %weights_view, %up_view, %down_view, %output_view) : (index, index, index, index, index, index, index, index, index, index, view<3xi32>, view<{C_p}x{D_p}xf32>, view<{C_p}x{T_p}xi32>, view<{C_p}x{T_p}xf32>, view<{UB_p}xi8>, view<{DB_p}xi8>, view<{C_p}x{D_p}xf32>)
"""
    provider_buffers = [
        ("count", "i32", 3, -99),
        ("input", "f32", C_p * D_p, -777.0),
        ("ids", "i32", C_p * T_p, -99),
        ("weights", "f32", C_p * T_p, -777.0),
        ("up", "i8", UB_p, 99),
        ("down", "i8", DB_p, 99),
        ("output", "f32", C_p * D_p, -9.0),
    ]
    provider_inputs = {
        "count": prep.bytes_of([15, 0, 0], "i"),
        "input": prep.bytes_of([1.0] * (C_p * D_p), "f"),
        "ids": prep.bytes_of(list(range(T_p)) * C_p, "i"),
        "weights": prep.bytes_of(([1.0] + [0.0] * (T_p - 1)) * C_p, "f"),
        "up": up_p,
        "down": down_p,
    }
    provider_outputs = {
        "output": prep.bytes_of([32768.0] * (15 * D_p) + [0.0] * (2 * D_p), "f"),
    }
    lines.append(
        prep.scenario(
            "gfx908.mxfp4_relu2_provider",
            provider_buffers,
            provider_inputs,
            provider_outputs,
            provider_command,
        )
    )
    # Packed-prefix multi-row buckets at the maximum token stride T=10, with
    # an empty bucket between live buckets and an odd N tail on the narrow
    # (32 lanes per column) GEMV path.
    K, N, X, G, T, M = 32, 17, 4, 192, 10, 1
    case(
        "gfx908.mxfp4_gemv_packed_prefix",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [2, -1, 4],
        [(r, (r * 7 + 3) % T) for r in range(10)]
        + [(64 + r, (r * 3 + 1) % T) for r in range(2)],
        [[((k * 5 + 3) % 17 - 8) / 8.0 for k in range(K)]],
        [[1.0, 0.5]],
    )
    # Down-projection token kind, occupied-prefix clipping, and a wider packed
    # prefix in the second bucket.
    K, N, X, G, T, M = 64, 25, 4, 192, 7, 1
    case(
        "gfx908.mxfp4_gemv_down_tail",
        G,
        M,
        T,
        X,
        K,
        N,
        0,
        [0, 2, 3],
        [(0, 0), (1, 5), (64, 2), (65, 6), (66, 1)],
        [[((k * 3 + r * 7) % 13 - 6) / 4.0 for k in range(K)] for r in range(G)],
        [[1.0, (0.5, 1.0, 2.0, 1.0)[r % 4]] for r in range(G)],
        clip=True,
        occupied=128,
    )
    # Extreme and subnormal MXFP4 exponents on the single-token GEMV path.
    K, N, X, G, T, M = 64, 24, 4, 128, 10, 1
    case(
        "gfx908.mxfp4_gemv_extreme",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [1, 3],
        [(0, 0), (1, 4), (2, 9), (64, 1), (65, 8)],
        [[((k * 5 + 3) % 17 - 8) / 8.0 for k in range(K)]],
        [[1.0, 0.5]],
        extreme=True,
        exponents=(0, 1, 2, 100, 113, 114, 121, 127, 130, 140, 141),
    )
    # Wide-N tail: N >= 2048 selects eight lanes per output column.
    K, N, X, G, T, M = 32, 2051, 1, 64, 5, 1
    case(
        "gfx908.mxfp4_gemv_wide_tail",
        G,
        M,
        T,
        X,
        K,
        N,
        5,
        [0],
        [(0, 3)],
        [[((k * 5 + 3) % 17 - 8) / 8.0 for k in range(K)]],
        [[1.0, 0.5]],
    )
    return "".join(lines)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-2]}
    prep_path = Path(paths["preparation_subjects_fixtures.py"])
    sys.path.insert(0, str(prep_path.parent))
    sys.path.insert(0, str(prep_path.parent.parent))
    prep = load(str(prep_path), "wave64_prep")
    mode, destination = sys.argv[-2:]
    if mode == "routing":
        Path(destination).write_text(routing_file(prep), encoding="utf-8")
    elif mode == "experts":
        Path(destination).write_text(experts_file(prep), encoding="utf-8")
    else:
        raise ValueError(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
