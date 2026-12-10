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

"""Exercise the runtime's Host cost configuration through the native scheduler."""

from test.ci_system.ci_register import register_cuda_ci

import pytest

register_cuda_ci(est_time=10, suite="runtime-1gpu")

pytest.importorskip("tokenspeed_engine.scheduler")

from tokenspeed_engine.scheduler import AttnKind, CacheGroupConfig, Scheduler

from tokenspeed.runtime.engine.scheduler_utils import make_config


def _config(divisor: float | None):
    return make_config(
        num_device_pages=32,
        max_scheduled_tokens=32,
        max_batch_size=8,
        prefix_granularity=2,
        num_host_pages=32,
        disable_l2_cache=False,
        enable_l3_storage=False,
        role="fused",
        prefix_cache_evict_policy="gds",
        evict_host_tail_checkpoints_first=False,
        prefix_cache_gds_prefill_cost=(0.25, 0.5),
        prefix_cache_gds_disk_block_costs=(),
        prefix_cache_gds_host_cost_divisor=divisor,
        max_resident_requests=8,
        num_snapshot_pages=1,
        host_group_packing=(1, 1),
        max_retracted_requests=0,
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
        host_write_policy="write_back",
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
        cache_groups=(
            CacheGroupConfig(
                group_id="history",
                block_granularity=2,
                total_pages=32,
                attn_kind=AttnKind.Full,
            ),
            CacheGroupConfig(
                group_id="state",
                block_granularity=0,
                total_pages=32,
                attn_kind=AttnKind.State,
            ),
        ),
    )


@pytest.mark.parametrize("divisor", [1.5, 16.0, 1024.0])
def test_runtime_preserves_explicit_host_divisor(divisor: float) -> None:
    config = _config(divisor)
    assert config.prefix_cache_gds_host_cost_divisor == divisor
    Scheduler(config)


@pytest.mark.parametrize("divisor", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_native_scheduler_rejects_invalid_host_divisor(divisor: float | None) -> None:
    with pytest.raises(ValueError, match="Host"):
        Scheduler(_config(divisor))
