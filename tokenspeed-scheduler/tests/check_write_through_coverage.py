# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Replay an admission that loses eight checkpoints, one dirty route at a time."""

import argparse
import csv
import io
import math
import os
import statistics
import subprocess
import sys


def measure(benchmark: str, kv_blocks: int) -> float:
    # The same saturated Device layout admits either one or eight checkpoint losses.
    run = subprocess.run(
        [
            benchmark,
            "gds",
            "free",
            "384",
            "15",
            str(kv_blocks),
            "8",
            "3",
            "2",
            "write_through",
        ],
        capture_output=True,
        text=True,
    )
    if run.returncode:
        sys.exit(f"benchmark exited with {run.returncode}\n{run.stderr}")
    (row,) = csv.DictReader(io.StringIO(run.stdout))
    initial = tuple(
        int(row[k])
        for k in ("initial_ready", "initial_device_ready", "dependency_leaves")
    )
    if initial != (384, 384, 3456):
        sys.exit(f"unexpected initial cache layout {initial}")
    (plan,) = (
        line.split(",")[1:]
        for line in run.stderr.splitlines()
        if line.startswith("tiered_plan,")
    )
    losses = kv_blocks // 8
    # Device removals, Host removals, copies, checkpoint losses, fresh rejections.
    if tuple(map(int, plan)) != (kv_blocks + losses, 0, 0, losses, 0):
        sys.exit(f"unexpected write-through plan {plan}")
    samples = [
        float(line.split(",")[3])
        for line in run.stderr.splitlines()
        if line.startswith("sample_us,")
    ]
    if len(samples) != 15 or any(not math.isfinite(t) or t <= 0 for t in samples):
        sys.exit(f"invalid CPU samples {samples}")
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark")
    parser.add_argument(
        "--check-scaling",
        action="store_true",
        help="check relative CPU cost on a Release build",
    )
    parser.add_argument(
        "--max-cpu-us", type=float, help="calibrated CPU limit for the 64-block case"
    )
    args = parser.parse_args()
    if args.max_cpu_us is not None and (
        not math.isfinite(args.max_cpu_us) or args.max_cpu_us <= 0
    ):
        parser.error("--max-cpu-us must be finite and positive")

    if args.check_scaling:
        # Alternate run order on the same core. Compare the median of independent process medians.
        if sys.platform.startswith("linux"):
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        medians = {8: [], 64: []}
        for order in ((8, 64), (64, 8), (8, 64)):
            for kv_blocks in order:
                medians[kv_blocks].append(measure(args.benchmark, kv_blocks))
        control, pressure = (statistics.median(medians[blocks]) for blocks in (8, 64))
        ratio = pressure / control
        print(
            f"8 blocks: {control:.1f} us, 64 blocks: {pressure:.1f} us, CPU ratio: {ratio:.2f}"
        )
        if ratio > 1.75:
            sys.exit(
                f"incremental coverage regression: 64/8-block CPU ratio {ratio:.2f} exceeds 1.75"
            )
    else:
        pressure = measure(args.benchmark, 64)
        print(f"64 blocks: {pressure:.1f} us median thread CPU")
    if args.max_cpu_us is not None and pressure > args.max_cpu_us:
        sys.exit(
            f"64-block CPU regression: {pressure:.1f} us exceeds {args.max_cpu_us:.1f} us"
        )


if __name__ == "__main__":
    main()
