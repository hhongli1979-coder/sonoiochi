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
import glob

from mindspore.profiler.analysis.parser.base_parser import BaseParser
from mindspore.profiler.platform.prof_context import ProfContext
from mindspore.profiler.common.util import ProfilerPathManager
from mindspore.profiler.common.path_manager import PathManager


class AscendTailParser(BaseParser):
    """
    This parser is used at the end of the entire parser's chain table to do some closing work.
    For example, data simplification, etc.
    """

    def __init__(self):
        super().__init__()
        self._prof_context = ProfContext()
        self._output_path = self._prof_context.output_path
        self._ascend_ms_path = self._prof_context.ascend_ms_path
        self._msprof_output_path = self._prof_context.msprof_output_path
        self._data_simplification = self._prof_context.data_simplification
        self._device_id = self._prof_context.device_id
        self._ascend_profiler_output_path = os.path.join(
            self._ascend_ms_path, "ASCEND_PROFILER_OUTPUT"
        )
        self._mindstudio_profiler_output_path = os.path.join(
            self._msprof_output_path, "mindstudio_profiler_output"
        )

    def _parse(self, data=None):
        self._copy_file_to_ascend_ms()

        if self._data_simplification:
            self._simplify_data()

    def _simplify_data(self):
        ProfilerPathManager.simplify_data(self._output_path, self._data_simplification)

    def _copy_file_to_ascend_ms(self):
        # 0: source file path, 1: destination file path
        files_to_copy = [
            (
                os.path.join(
                    self._output_path, f"profiler_info_{self._device_id}.json"
                ),
                os.path.join(
                    self._ascend_ms_path, f"profiler_info_{self._device_id}.json"
                ),
            ),
            (
                os.path.join(self._output_path, "profiler_metadata.json"),
                os.path.join(self._ascend_ms_path, "profiler_metadata.json"),
            ),
            (
                os.path.join(
                    self._output_path, f"ascend_timeline_display_{self._device_id}.json"
                ),
                os.path.join(self._ascend_profiler_output_path, "trace_view.json"),
            ),
            (
                os.path.join(
                    self._output_path, f"operator_memory_{self._device_id}.csv"
                ),
                os.path.join(self._ascend_profiler_output_path, "operator_memory.csv"),
            ),
        ]

        for src, dst in files_to_copy:
            PathManager.copy_file(src, dst)

        # copy static_op_mem.csv
        static_op_mem_path = os.path.join(
            self._mindstudio_profiler_output_path, "static_op_mem_*.csv"
        )
        src_static_op_mem_path = glob.glob(static_op_mem_path)
        if src_static_op_mem_path:
            PathManager.copy_file(
                src_static_op_mem_path[0],
                os.path.join(self._ascend_profiler_output_path, "static_op_mem.csv"),
            )

        # copy op_statistic.csv
        src_op_statistics_path = os.path.join(
            self._mindstudio_profiler_output_path, "op_statistic_*.csv"
        )
        src_op_statistics_path = glob.glob(src_op_statistics_path)
        if src_op_statistics_path:
            PathManager.copy_file(
                src_op_statistics_path[0],
                os.path.join(self._ascend_profiler_output_path, "op_statistic.csv"),
            )
