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

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendStepTraceViewer(BaseViewer):
    step_trace_raw_detail_time = "step_trace_raw_{}_detail_time.csv"

    def __init__(self):
        super().__init__()
        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._rank_id = self._prof_context.rank_id
        self._init_paths()
        self._init_data_dtype()

        self._steptrace = None
        self._steptrace_detail = None

    def save(self, data):
        try:
            self._check_input_data(data)
            self._parse_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save step trace data: %s", e)

    def _init_paths(self):
        self._step_trace_raw_detail_time_path = os.path.join(
            self._output_path, self.step_trace_raw_detail_time.format(self._rank_id)
        )

    def _check_input_data(self, data):
        self._steptrace = data.get("steptrace", [])

        if not self._steptrace or not isinstance(self._steptrace, np.ndarray):
            raise ValueError("steptrace is empty or not a numpy array")

    def _init_data_dtype(self):
        self._steptrace_detail_dt = np.dtype(
            [
                ("step_num", object),
                ("start_point", np.int64),
                ("end_point", np.int64),
                ("total", np.int64),
                ("fp_point", np.int64),
                ("bp_point", np.int64),
            ]
        )

    def _parse_data(self):
        for name in self._steptrace.dtype.names[9::2]:
            self._steptrace_detail_dt.extend(
                [
                    (name, np.int64),
                    (f"{name}_start_point", np.int64),
                    (f"{name}_end_point", np.int64),
                ]
            )

        self._steptrace_detail = np.empty(
            (len(self._steptrace),), dtype=self._steptrace_detail_dt
        )

        unit = 1e5
        self._steptrace_detail["step_num"] = self._steptrace["Iteration ID"]
        self._steptrace_detail["start_point"] = (
            self._steptrace["FP Start"] - self._steptrace["Data Aug Bound"]
        ) * unit
        self._steptrace_detail["end_point"] = self._steptrace["Iteration End"] * unit
        self._steptrace_detail["total"] = (
            self._steptrace["Iteration Time"] + self._steptrace["Data Aug Bound"]
        ) * unit
        self._steptrace_detail["fp_point"] = self._steptrace["FP Start"] * unit
        self._steptrace_detail["bp_point"] = self._steptrace["BP End"] * unit
        self._steptrace_detail["iteration_interval"] = (
            self._steptrace["Data Aug Bound"] * unit
        )
        self._steptrace_detail["fp_and_bp"] = self._steptrace["FP to BP Time"] * unit
        self._steptrace_detail["tail"] = self._steptrace["Iteration Refresh"] * unit

        for name in self._steptrace.dtype.names[9::2]:
            self._steptrace_detail[name] = self._steptrace[f"{name} duration"] * unit
            self._steptrace_detail[f"{name}_start_point"] = self._steptrace[name] * unit
            self._steptrace_detail[f"{name}_end_point"] = (
                self._steptrace[name] + self._steptrace[f"{name} duration"]
            ) * unit

        if self._steptrace_detail.shape[0] > 1:
            avg_values = np.mean(self._steptrace_detail.tolist(), axis=0)
            avg_row = np.array([tuple(avg_values)], dtype=self._steptrace_detail_dt)
        else:
            avg_row = self._steptrace_detail[0]
        avg_row["step_num"] = "-"
        self._steptrace_detail = np.append(self._steptrace_detail, avg_row)

    def _write_data(self):
        FileManager.create_csv_file(
            self._step_trace_raw_detail_time_path,
            self._steptrace_detail.tolist(),
            self._steptrace_detail.dtype.names,
        )
