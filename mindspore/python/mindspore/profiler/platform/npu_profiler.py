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
import os
import glob
import json

from mindspore import context
from mindspore import log as logger
import mindspore._c_dataengine as cde
import mindspore._c_expression as c_expression
from mindspore.profiler.common.registry import PROFILERS
from mindspore.profiler.common.constant import DeviceTarget, ProfilerActivity

from mindspore._c_expression import _framework_profiler_enable_mi
from mindspore.profiler.common.profiler_context import ProfilerContext
from mindspore.profiler.platform.base_profiler import BaseProfiler
from mindspore.profiler.common.profiler_path_manager import ProfilerPathManager
from mindspore.profiler.analysis.task_manager import TaskManager
from mindspore.profiler.common.profiler_info import ProfilerInfo
from mindspore.profiler.analysis.parser.ascend_cann_parser import AscendMsprofParser
from mindspore.profiler.analysis.parser.ms_framework_parser import FrameworkParser
from mindspore.profiler.analysis.viewer.ms_dataset_viewer import MsDatasetViewer
from mindspore.profiler.analysis.time_converter import TimeConverter
from mindspore.profiler.analysis.parser.framework_cann_relation_parser import FrameworkCannRelationParser
from mindspore.profiler.analysis.viewer.ascend_timeline_viewer import AscendTimelineViewer
from mindspore.profiler.analysis.viewer.ascend_kernel_details_viewer import AscendKernelDetailsViewer
from mindspore.profiler.analysis.viewer.ascend_step_trace_time_viewer import AscendStepTraceTimeViewer
from mindspore.profiler.analysis.parser.ms_minddata_parser import MindDataParser
from mindspore.profiler.analysis.viewer.ms_minddata_viewer import (
    MindDataPipelineRawViewer,
    MindDataPiplineSummaryViewer,
)


@PROFILERS.register_module(DeviceTarget.NPU.value)
class NpuProfiler(BaseProfiler):
    """
    NPU platform profiler
    """

    def __init__(self) -> None:
        super().__init__()
        self._prof_ctx = ProfilerContext()
        self._profiler_info = ProfilerInfo()
        # create profiler paths
        self._profiler_path_mgr = ProfilerPathManager()

        self._profiler = None
        if ProfilerActivity.NPU in self._prof_ctx.activities:
            self._profiler = c_expression.Profiler.get_instance(
                DeviceTarget.NPU.value
            )
            # initialize profiler backend
            self._profiler.init(
                self._prof_ctx.ascend_ms_dir,
                int(self._prof_ctx.device_id),
                json.dumps(self._prof_ctx.npu_profiler_params),
            )

        print(f"profiler param = {self._prof_ctx.npu_profiler_params}")
        # record original profiler params
        self._profiler_info.profiler_parameters = self._prof_ctx.original_params
        self._profiler_info.ms_profiler_info = {
            "context_mode": context.get_context("mode"),
            "rank_id": self._prof_ctx.rank_id,
        }

        # initialize minddata profiler
        if self._prof_ctx.data_process:
            self._md_profiler = cde.GlobalContext.profiling_manager()
            self._md_profiler.init()
            logger.info("NpuProfiler init minddata profiler")

        self._prof_mgr = c_expression.ProfilerManager.get_instance()
        if ProfilerActivity.CPU in self._prof_ctx.activities:
            _framework_profiler_enable_mi()
            self._prof_mgr.set_profile_framework("time")
            logger.info("NpuProfiler enable framework profiler")
        else:
            self._prof_mgr.set_profile_framework("NULL")
            logger.info("NpuProfiler disable framework profiler")

        print("self._prof_ctx.output_path: ", self._prof_ctx.output_path)
        print("self._prof_ctx.ascend_ms_dir: ", self._prof_ctx.ascend_ms_dir)
        print("self._prof_ctx.framework_path: ", self._prof_ctx.framework_path)

    def start(self) -> None:
        """Start profiling."""
        logger.info("NpuProfiler start.")
        if self._profiler:
            self._profiler.start()

        if self._prof_ctx.data_process:
            self._md_profiler.start()

    def stop(self) -> None:
        """Stop profiling."""
        logger.info("NpuProfiler stop.")
        if self._profiler:
            self._profiler.stop()

        if self._prof_ctx.data_process:
            self._md_profiler.stop()
            self._md_profiler.save(self._prof_ctx.framework_path)
            print(f"save md profiler data: {self._prof_ctx.framework_path}")

        self._profiler_info.save(self._prof_ctx.ascend_ms_dir, self._prof_ctx.rank_id)

    def analyse(self, **kwargs) -> None:
        """Analyse the profiling data."""
        logger.info("NpuProfiler analyse.")

        self._pre_analyse()

        parser_time = NPUProfilerAnalysis.analyse(**self._prof_ctx.to_dict())
        self._profiler_info.analysis_cost_time = parser_time
        self._profiler_info.save(self._prof_ctx.ascend_ms_dir, self._prof_ctx.rank_id)
        self._profiler_path_mgr.reset_ascend_ms_dir()

    def finalize(self) -> None:
        """Finalize profiling data."""
        logger.info("NpuProfiler finalize.")
        if self._profiler:
            self._profiler.finalize()

    def _pre_analyse(self) -> None:
        prof_dir = glob.glob(os.path.join(self._prof_ctx.ascend_ms_dir, "PROF_*"))
        if not prof_dir:
            logger.error(f"No profiler data found in {self._prof_ctx.ascend_ms_dir}")
            return
        # set msprof profile path
        self._prof_ctx.msprof_profile_path = prof_dir[0]

        # create output path
        self._profiler_path_mgr.create_output_path()
        self._profiler_info.load_time_parameters(
            self._prof_ctx.msprof_profile_path,
            self._prof_ctx.msprof_profile_host_path
        )
        TimeConverter.init_parameters(**self._profiler_info.time_parameters)


class NPUProfilerAnalysis:

    _task_mgr = TaskManager()

    @classmethod
    def analyse(cls, **kwargs) -> dict:
        cls._task_mgr.create_flow(
            AscendMsprofParser(**kwargs),
            FrameworkParser(**kwargs).register_post_hook(
                MsDatasetViewer(**kwargs).save
            ),
            FrameworkCannRelationParser(**kwargs)
            .register_post_hook(AscendTimelineViewer(**kwargs).save)
            .register_post_hook(AscendStepTraceTimeViewer(**kwargs).save)
            .register_post_hook(AscendKernelDetailsViewer(**kwargs).save),
            flow_name="cann_flow",
            show_process=True,
        )

        enable_data_process = kwargs.get("data_process", False)
        if enable_data_process:
            cls._task_mgr.create_flow(
                MindDataParser(**kwargs)
                .register_post_hook(MindDataPipelineRawViewer(**kwargs).save)
                .register_post_hook(MindDataPiplineSummaryViewer(**kwargs).save),
                flow_name="minddata_flow",
                show_process=False,
            )

        cls._task_mgr.run()

        return cls._task_mgr.cost_time
