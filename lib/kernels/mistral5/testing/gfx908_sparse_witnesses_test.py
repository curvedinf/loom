# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
import subprocess
import sys


def main():
    runner, fixture = sys.argv[1], sys.argv[2]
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
        summary["scenario_count"] != 9
        or summary["trial_count"] != 9
        or summary["failed_trial_count"]
        or summary["skipped_scenario_count"]
    ):
        raise RuntimeError("expected all 9 gfx908 sparse witnesses to pass")


if __name__ == "__main__":
    main()
