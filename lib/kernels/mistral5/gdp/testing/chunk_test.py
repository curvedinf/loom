# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compare the chunked and serial GDP recurrent kernels on one device.

The fixture module writes both realizations of every scenario to NPY files;
this driver runs each scenario through loom-test under the access sanitizer
and checks the chunked outputs and final matrices against the serial kernel.
Output errors use the serial relative gate with a per-span floor of
max(1e-3, 1e-3 * max|serial output|), so small outputs stay on the fixed
1e-3 floor while large dynamic-range witnesses absorb cancellation noise.
State errors are normalized by the maximum serial state magnitude. Non-finite
actual or expected values fail immediately. A repeated chunk launch must match
byte-for-byte under the access sanitizer.
"""

import array
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

OUT_MAX = 1e-3
OUT_RMS = 1e-5
STATE_MAX = 5e-5
STATE_RMS = 5e-6
FLOOR = 1e-3
SCALE_FLOOR = 1e-3


def read_npy(path, kind):
    data = Path(path).read_bytes()
    start = 10 + int.from_bytes(data[8:10], "little")
    values = array.array(kind)
    values.frombytes(data[start:])
    return values


def relative(actual, expected, count, offset=0, floor=FLOOR):
    worst = 0.0
    total = 0.0
    for i in range(offset, offset + count):
        a = actual[i]
        e = expected[i]
        if not (math.isfinite(a) and math.isfinite(e)):
            return math.inf, math.inf
        scale = max(abs(e), floor)
        error = abs(a - e) / scale
        worst = max(worst, error)
        total += error * error
    return worst, (total / count) ** 0.5 if count else 0.0


def max_magnitude(values, count, offset=0):
    peak = 0.0
    for i in range(offset, offset + count):
        value = values[i]
        if not math.isfinite(value):
            return math.inf
        peak = max(peak, abs(value))
    return peak


def normalized(actual, expected, count, offset=0):
    worst = 0.0
    total = 0.0
    peak = 0.0
    for i in range(offset, offset + count):
        a = actual[i]
        e = expected[i]
        if not (math.isfinite(a) and math.isfinite(e)):
            return math.inf, math.inf
        error = abs(a - e)
        worst = max(worst, error)
        total += error * error
        peak = max(peak, abs(e))
    scale = max(peak, FLOOR)
    return worst / scale, (total / count) ** 0.5 / scale if count else 0.0


def main():
    tester, module, source = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    fixtures = module.parent
    device = sys.argv[4] if len(sys.argv) > 4 else "amdgpu://0"
    target = sys.argv[5] if len(sys.argv) > 5 else "amdgpu:gfx908"
    sys.path.insert(0, str(source.parent))
    from chunk_fixtures import CASES  # noqa: E402

    with open(fixtures / "cases.txt") as case_file:
        names = case_file.read().split()
    failures = 0
    for name in names:
        spec = next(c for c in CASES if c[0] == name)
        _, tokens, heads, kd, vd, updates, spans, _, _profile = spec
        words = heads * vd * kd
        results = {}
        raw = {}
        for scenario in ("chunk_run", "chunk_repeat", "serial_run"):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                result = subprocess.run(
                    [
                        tester,
                        str(module),
                        f"--device={device}",
                        f"--target={target}",
                        "--sanitizer=access",
                        f"--case=@{name}.{scenario}",
                        f"--file-output-root={root}",
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode:
                    print(result.stdout[-2000:], result.stderr[-2000:])
                    failures += 1
                    break
                summary = json.loads(result.stdout)
                assert summary["failed_trial_count"] == 0, summary
                record = f"scenario-{name}.{scenario}".replace(".", "%2E")
                base = root / record / "configuration-0/trial-0-0/actual"
                results[scenario] = (
                    read_npy(base / "out.npy", "f"),
                    read_npy(base / "final.npy", "f"),
                )
                raw[scenario] = (
                    (base / "out.npy").read_bytes(),
                    (base / "final.npy").read_bytes(),
                )
        if len(results) != 3:
            continue
        deterministic = raw["chunk_run"] == raw["chunk_repeat"]
        chunk_out, chunk_state = results["chunk_run"]
        serial_out, serial_state = results["serial_run"]
        worst_out = rms_out = 0.0
        worst_state = rms_state = 0.0
        state_relative = 0.0
        for index, (begin, end, _) in enumerate(spans):
            if end <= begin:
                continue
            count = (end - begin) * heads * vd
            offset = begin * heads * vd
            floor = max(FLOOR, SCALE_FLOOR * max_magnitude(serial_out, count, offset))
            worst, rms = relative(chunk_out, serial_out, count, offset, floor=floor)
            worst_out, rms_out = max(worst_out, worst), max(rms_out, rms)
            worst, rms = normalized(
                chunk_state, serial_state, words, 2 * words * index + words
            )
            worst_state, rms_state = max(worst_state, worst), max(rms_state, rms)
            rel, _ = relative(
                chunk_state, serial_state, words, 2 * words * index + words
            )
            state_relative = max(state_relative, rel)
        status = (
            "ok"
            if worst_out <= OUT_MAX
            and rms_out <= OUT_RMS
            and worst_state <= STATE_MAX
            and rms_state <= STATE_RMS
            and deterministic
            else "FAIL"
        )
        failures += status != "ok"
        print(
            f"{name}: tokens={tokens} heads={heads} kd={kd} vd={vd} updates={updates} "
            f"output max {worst_out:.3e} rms {rms_out:.3e} | "
            f"state max {worst_state:.3e} rms {rms_state:.3e} "
            f"(floor-relative max {state_relative:.3e}) "
            f"deterministic={'yes' if deterministic else 'NO'} {status}"
        )
    if failures:
        raise SystemExit(f"{failures} chunked GDP scenarios failed")
    print(f"passed {len(names)} scenarios")


if __name__ == "__main__":
    main()
