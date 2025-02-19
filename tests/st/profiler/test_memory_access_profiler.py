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
"""test memory access profiler"""
import glob
import tempfile

import numpy as np

from mindspore import Tensor, context
import mindspore
from mindspore.profiler import Profiler
from mindspore.profiler import ProfilerLevel, AicoreMetrics

from file_check import FileChecker
from model_zoo import TinyAddNet
from tests.mark_utils import arg_mark


def train(add):
    """ Train add net"""
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 3, 3, 4).astype(np.float32)
    add(Tensor(x), Tensor(y))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_memory_access_graph_profiler():
    """
    Feature: Aicore metrics is memory access Profiler
    Description: This test case verifies that the profiler can gather memory access data
    profiling the network at specified steps.
    Expectation: The profiler should step profiling the network without any exceptions
    and generate the expected profiling data.
    """
    with tempfile.TemporaryDirectory(suffix="_graph_memory_access_profiler") as tmpdir:
        context.set_context(mode=mindspore.GRAPH_MODE, device_target="Ascend")
        context.set_context(jit_config={"jit_level": "O0"})
        add = TinyAddNet()
        schedule = mindspore.profiler.schedule(wait=1, warmup=1, active=2, repeat=1, skip_first=1)
        with Profiler(profiler_level=ProfilerLevel.Level1,
                      output_path=tmpdir,
                      schedule=schedule,
                      aic_metrics=AicoreMetrics.MemoryAccess,
                      on_trace_ready=mindspore.profiler.tensor_board_trace_handler) as profiler:
            for _ in range(8):
                train(add)
                profiler.step()
        # Check kernel_details.csv
        kernel_details_path = glob.glob(f"{tmpdir}/*_ascend_ms/"
                                        f"ASCEND_PROFILER_OUTPUT/kernel_details.csv")[0]
        FileChecker.check_csv_headers(kernel_details_path, ["aic_read_main_memory_data",
                                                            "aic_write_main_memory_data",
                                                            "aic_GM_to_L1_data",
                                                            "aic_L0C_to_L1_data",
                                                            "aic_L0C_to_GM_data",
                                                            "aic_GM_to_UB_data",
                                                            "aic_UB_to_GM_data",
                                                            "aiv_read_main_memory_data",
                                                            "aiv_write_main_memory_data",
                                                            "aiv_GM_to_L1_data",
                                                            "aiv_L0C_to_L1_data",
                                                            "aiv_L0C_to_GM_data",
                                                            "aiv_GM_to_UB_data",
                                                            "aiv_UB_to_GM_data"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_memory_access_kbk_profiler():
    """
    Feature: Aicore metrics is memory access Profiler
    Description: This test case verifies that the profiler can gather memory access data
    profiling the network at specified steps.
    Expectation: The profiler should step profiling the network without any exceptions
    and generate the expected profiling data.
    """
    with tempfile.TemporaryDirectory(suffix="_kbk_memory_access_profiler") as tmpdir:
        context.set_context(mode=mindspore.GRAPH_MODE, device_target="Ascend")
        context.set_context(jit_config={"jit_level": "O2"})
        add = TinyAddNet()
        schedule = mindspore.profiler.schedule(wait=1, warmup=1, active=2, repeat=1, skip_first=1)
        with Profiler(profiler_level=ProfilerLevel.Level1,
                      output_path=tmpdir,
                      schedule=schedule,
                      aic_metrics=AicoreMetrics.MemoryAccess,
                      on_trace_ready=mindspore.profiler.tensor_board_trace_handler) as profiler:
            for _ in range(8):
                train(add)
                profiler.step()
        # Check kernel_details.csv
        kernel_details_path = glob.glob(f"{tmpdir}/*_ascend_ms/"
                                        f"ASCEND_PROFILER_OUTPUT/kernel_details.csv")[0]
        FileChecker.check_csv_headers(kernel_details_path, ["aic_read_main_memory_data",
                                                            "aic_write_main_memory_data",
                                                            "aic_GM_to_L1_data",
                                                            "aic_L0C_to_L1_data",
                                                            "aic_L0C_to_GM_data",
                                                            "aic_GM_to_UB_data",
                                                            "aic_UB_to_GM_data",
                                                            "aiv_read_main_memory_data",
                                                            "aiv_write_main_memory_data",
                                                            "aiv_GM_to_L1_data",
                                                            "aiv_L0C_to_L1_data",
                                                            "aiv_L0C_to_GM_data",
                                                            "aiv_GM_to_UB_data",
                                                            "aiv_UB_to_GM_data"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_memory_access_py_native_profiler():
    """
    Feature: Aicore metrics is memory access Profiler
    Description: This test case verifies that the profiler can gather memory access data
    profiling the network at specified steps.
    Expectation: The profiler should step profiling the network without any exceptions
    and generate the expected profiling data.
    """
    with tempfile.TemporaryDirectory(suffix="_py_native_memory_access_profiler") as tmpdir:
        context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
        add = TinyAddNet()
        schedule = mindspore.profiler.schedule(wait=1, warmup=1, active=2, repeat=1, skip_first=1)
        with Profiler(profiler_level=ProfilerLevel.Level1,
                      output_path=tmpdir,
                      schedule=schedule,
                      aic_metrics=AicoreMetrics.MemoryAccess,
                      on_trace_ready=mindspore.profiler.tensor_board_trace_handler) as profiler:
            for _ in range(8):
                train(add)
                profiler.step()
        # Check kernel_details.csv
        kernel_details_path = glob.glob(f"{tmpdir}/*_ascend_ms/"
                                        f"ASCEND_PROFILER_OUTPUT/kernel_details.csv")[0]
        FileChecker.check_csv_headers(kernel_details_path, ["aic_read_main_memory_data",
                                                            "aic_write_main_memory_data",
                                                            "aic_GM_to_L1_data",
                                                            "aic_L0C_to_L1_data",
                                                            "aic_L0C_to_GM_data",
                                                            "aic_GM_to_UB_data",
                                                            "aic_UB_to_GM_data",
                                                            "aiv_read_main_memory_data",
                                                            "aiv_write_main_memory_data",
                                                            "aiv_GM_to_L1_data",
                                                            "aiv_L0C_to_L1_data",
                                                            "aiv_L0C_to_GM_data",
                                                            "aiv_GM_to_UB_data",
                                                            "aiv_UB_to_GM_data"])

