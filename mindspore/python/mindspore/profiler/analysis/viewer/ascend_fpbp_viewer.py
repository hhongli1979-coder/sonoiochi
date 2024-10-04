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
import numpy as np
from collections import defaultdict

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendFPBPViewer(BaseViewer):
    step_trace_point_info = "step_trace_point_info_{}.json"

    def __init__(self):
        super().__init__()
        self._op_summary = None
        self._steptrace = None
        self._points = None
        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._rank_id = self._prof_context.rank_id
        self._indent = None if self._prof_context.pretty_json else 1

    def save(self, data):
        try:
            self._check_input_data(data)
            self._parse_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save fpbp data: %s", e)

    def _check_input_data(self, data):
        self._op_summary = data.get("op_summary", [])
        self._steptrace = data.get("steptrace", [])

        if not self._op_summary or not isinstance(self._op_summary, np.ndarray):
            raise ValueError("op_summary is empty or not a numpy array")

        if self._op_summary.shape[0] == 0:
            raise ValueError("op_summary is empty")

    def _parse_data(self):
        steptrace = self._steptrace[self._steptrace["Iteration ID"] == 1]
        steptrace = steptrace[(steptrace["FP Start"] != 0) & (steptrace["BP End"] != 0)]
        if steptrace.size:
            op_summary = self._op_summary[
                np.argsort(self._op_summary["Task Start Time"])
            ]
            fp_index = (
                np.searchsorted(
                    op_summary["Task Start Time"], steptrace["FP Start"], side="right"
                )
                - 1
            )
            bp_index = (
                np.searchsorted(
                    op_summary["Task Start Time"] + op_summary["Task Duration"],
                    steptrace["BP End"],
                    side="left",
                )
                - 1
            )

            self.points = defaultdict()
            self.points["fp_start"] = op_summary[fp_index[0]]["Op Name"]
            self.points["bp_end"] = op_summary[bp_index[0]]["Op Name"]

    def _write_data(self):
        if not self._points:
            logger.warning("AscendFPBPViewer no points to write")
            return

        FileManager.create_json_file(
            self._output_path,
            self._points,
            self.step_trace_point_info.format(self._rank_id),
            self._indent,
        )
