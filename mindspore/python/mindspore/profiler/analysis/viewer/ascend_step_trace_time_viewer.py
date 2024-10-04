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


class AscendStepTraceTimeViewer(BaseViewer):
    """Ascend Step Trace Time Viewer"""

    step_trace_time_header = [
        "Step",
        "Computing",
        "Communication(Not Overlapped)",
        "Overlapped",
        "Communication",
        "Free",
        "Stage",
        "Bubble",
        "Communication(Not Overlapped and Exclude Receive)",
    ]

    def __init__(self):
        super().__init__()
        self._prof_context = ProfilerContext()
        self._step_trace_time_path = os.path.join(
            self._prof_context.output_path, "step_trace_time.csv"
        )
        self._msprof_data = None

        self._init_data_type()

        self._step_trace_time = {
            "Step": None,
            "Computing": 0,
            "comunNotOverlp": 0,
            "Overlapped": 0,
            "Communication": 0,
            "Free": 0,
            "Stage": 0,
            "Bubble": 0,
            "comunNotOverlpRec": 0,
        }

    def save(self, data):
        try:
            self._check_input_data(data)
            self._parse_msprof_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save step trace time data: %s", e)

    def _write_data(self):
        FileManager.create_csv_file(
            self._step_trace_time_path,
            [v for _, v in self._step_trace_time.items()],
            self.step_trace_time_header,
        )

    def _parse_msprof_data(self):
        # 计算各个步骤的持续时间
        names = ["Computing", "Communication(Not Overlapped)", "Communication", "Free"]
        for name in names:
            self._step_trace_time[name] = np.sum(
                self._msprof_data[self._msprof_data["name"] == name]["dur"]
            )

        # 计算 Bubble 时间
        self._step_trace_time["Bubble"] = np.sum(
            self._msprof_data[
                np.char.find(self._msprof_data["name"].astype("str"), "/Receive-op")
                >= 0
            ]["dur"]
        )

        # 计算 Overlapped 和 Stage 时间
        self._step_trace_time["Overlapped"] = (
            self._step_trace_time["Communication"]
            - self._step_trace_time["comunNotOverlp"]
        )
        self._step_trace_time["Stage"] = (
            np.max(self._msprof_data["ts"] + self._msprof_data["dur"])
            - np.min(self._msprof_data["ts"])
            - self._step_trace_time["Bubble"]
        )
        self._step_trace_time["comunNotOverlpRec"] = (
            self._step_trace_time["comunNotOverlp"] - self._step_trace_time["Bubble"]
        )

    def _init_data_type(self):
        self._msprof_data_df = np.dtype(
            [("name", object), ("ts", float), ("dur", float)]
        )

    def _check_input_data(self, data):
        msprof_json_data = data.get("msprof_json_data", {})

        if not msprof_json_data:
            raise ValueError("msprof json data is empty")

        msprof_data = []
        valid_names = {
            "Computing",
            "Communication",
            "Communication(Not Overlapped)",
            "Free",
        }

        for row in msprof_json_data:
            name = row.get("name", "")
            if name and (name in valid_names or "/Receive-op" in name):
                ts = row.get("ts", 0)
                dur = row.get("dur", 0)
                msprof_data.append((name, ts, dur))

        if not msprof_data:
            raise ValueError("msprof data is empty")

        self._msprof_data = np.array(msprof_data, dtype=self._msprof_data_df)
