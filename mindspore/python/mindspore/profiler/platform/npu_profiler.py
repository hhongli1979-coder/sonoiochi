# Copyright 2020-2024 Huawei Technologies Co., Ltd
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
"""NPU platform profiler."""
import json

from mindspore import log as logger
import mindspore._c_dataengine as cde
import mindspore._c_expression as c_expression
from mindspore.profiler.common.registry import PROFILERS
from mindspore.profiler.common.constant import DeviceTarget

from mindspore.profiler.common.profiler_context import ProfilerContext
from mindspore.profiler.platform.profiler_interface import ProfilerInterface
from mindspore.profiler.common.profiler_path_manager import ProfilerPathManager


@PROFILERS.register_module(DeviceTarget.ASCEND.value)
class NpuProfiler(ProfilerInterface):
    """
    NPU platform profiler
    """

    def __init__(self) -> None:
        super().__init__()
        self._prof_ctx = ProfilerContext()
        self._profiler = c_expression.Profiler.get_instance(DeviceTarget.ASCEND.value)

        # create profiler paths
        self._profiler_path_mgr = ProfilerPathManager()
        # initialize profiler backend
        self._profiler.init(
            self._prof_ctx.ascend_ms_dir,
            int(self._prof_ctx.device_id),
            json.dumps(self._prof_ctx.npu_profiler_params),
        )

        # initialize minddata profiler
        if self._prof_ctx.data_process:
            self._md_profiler = cde.GlobalContext.profiling_manager()
            self._md_profiler.init()
        
        print("self._prof_ctx.output_path: ", self._prof_ctx.output_path)
        print("self._prof_ctx.ascend_ms_dir: ", self._prof_ctx.ascend_ms_dir)
        print(f"self._prof_ctx.framework_path: {self._prof_ctx.framework_path}")

    def start(self) -> None:
        """Start profiling."""
        logger.info("NpuProfiler start.")
        self._profiler.start()

        if self._prof_ctx.data_process:
            self._md_profiler.start()

    def stop(self) -> None:
        """Stop profiling."""
        logger.info("NpuProfiler stop.")
        self._profiler.stop()

        if self._prof_ctx.data_process:
            self._md_profiler.stop()
            self._md_profiler.save(self._prof_ctx.framework_path)

    def analyse(self, **kwargs) -> None:
        """Analyse the profiling data."""
        logger.info("NpuProfiler analyse.")
