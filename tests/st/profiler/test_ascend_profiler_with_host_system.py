# Copyright 2024-2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""test ascend profiler with host system"""
import glob
import tempfile

import numpy as np

from mindspore import Tensor, context
import mindspore
from mindspore.profiler import HostSystem

from file_check import FileChecker
from model_zoo import TinyAddNet
from tests.mark_utils import arg_mark


def train(add):
    """ Train add net"""
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 3, 3, 4).astype(np.float32)
    add(Tensor(x), Tensor(y))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_host_sys_cpu_and_mem_kbk_profiler():
    """
    Feature: Host sys is cpu and mem Profiler
    Description: This test case verifies that the profiler can gather cpu and mem host system data
    profiling the network at specified steps.
    Expectation: The profiler should step profiling the network without any exceptions
    and generate the expected profiling data.
    """
    with tempfile.TemporaryDirectory(suffix="_kbk_host_sys_cpu_mem_profiler") as tmpdir:
        context.set_context(mode=mindspore.GRAPH_MODE, device_target="Ascend")
        context.set_context(jit_config={"jit_level": "O2"})
        add = TinyAddNet()
        # pylint: disable=protected-access
        experimental_config = mindspore.profiler._ExperimentalConfig(host_sys=[HostSystem.CPU, HostSystem.MEM])
        with mindspore.profiler.profile(schedule=mindspore.profiler.schedule(wait=1, warmup=1, active=2,
                                                                             repeat=1, skip_first=1),
                                        on_trace_ready=mindspore.profiler.tensorboard_trace_handler(tmpdir),
                                        experimental_config=experimental_config) as prof:
            for _ in range(8):
                train(add)
                prof.step()
        # Check host_cpu_usage.csv
        host_cpu_usage_path = glob.glob(f"{tmpdir}/*_ascend_ms/"
                                        f"ASCEND_PROFILER_OUTPUT/host_cpu_usage.csv")[0]
        FileChecker.check_csv_headers(host_cpu_usage_path, ["Device_id",
                                                            "Total Cpu Numbers",
                                                            "Occupied Cpu Number",
                                                            "Recommend Cpu Numbers"])
        # Check host_mem_usage.csv
        host_mem_usage_path = glob.glob(f"{tmpdir}/*_ascend_ms/"
                                        f"ASCEND_PROFILER_OUTPUT/host_mem_usage.csv")[0]
        FileChecker.check_csv_headers(host_mem_usage_path, ["Device_id",
                                                            "Total Memory(KB)",
                                                            "Peak Used Memory(KB)",
                                                            "Recommend Memory(KB)"])
        # Check profiler.log
        profiler_log_paths = glob.glob(f"{tmpdir}/*_ascend_ms/"
                                       f"logs/profiler_*.log")
        for profiler_log_path in profiler_log_paths:
            FileChecker.check_file_for_keyword(profiler_log_path, "error")
