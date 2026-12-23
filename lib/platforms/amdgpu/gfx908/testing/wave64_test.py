# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
import subprocess
import sys


def main():
    runner, fixture, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
    result = subprocess.run(
        [
            runner,
            fixture,
            "--device=amdgpu://0",
            "--target=amdgpu:gfx908",
            "--sanitizer=access",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    print(result.stdout, end="")
    result.check_returncode()
    summary = json.loads(result.stdout)
    if (
        summary["scenario_count"] != expected
        or summary["trial_count"] != expected
        or summary["failed_trial_count"]
        or summary["skipped_scenario_count"]
    ):
        raise RuntimeError(f"expected all {expected} gfx908 scenarios to pass")


if __name__ == "__main__":
    main()
