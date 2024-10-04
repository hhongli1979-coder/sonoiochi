# Copyright 2024 Huawei Technologies Co., Ltd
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
import os

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendKernelDetailsViewer(BaseViewer):
    def __init__(self):
        super().__init__()
        self._op_summary = None
        self._steptrace = None
        self._points = None
        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._mindstudio_profiler_output_path = (
            self._prof_context.mindstudio_profiler_output_path
        )
        self._ascend_ms_output_path = self._prof_context.ascend_ms_output_path

    def save(self, data=None):
        header_map = {
            "Op Name": "Name",
            "OP Type": "Type",
            "Task Type": "Accelerator Core",
            "Task Start Time(us)": "Start Time(us)",
            "Task Duration(us)": "Duration(us)",
            "Task Wait Time(us)": "Wait Time(us)",
        }
        try:
            op_summary_file_list = FileManager.get_csv_file_list_by_start_name(
                self._mindstudio_profiler_output_path, "op_summary"
            )
            kernel_details_file = os.path.join(
                self._ascend_ms_output_path, "kernel_details.csv"
            )
            FileManager.combine_csv_file(
                op_summary_file_list, kernel_details_file, header_map
            )
        except Exception as e:
            logger.error("Failed to save kernel details data: %s", e)
