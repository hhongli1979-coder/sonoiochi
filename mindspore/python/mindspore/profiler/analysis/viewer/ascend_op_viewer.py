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
import json
import numpy as np

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendOpViewer(BaseViewer):

    aicore_intermediate_detail = "aicore_intermediate_{}_detail.csv"
    aicore_intermediate_type = "aicore_intermediate_{}_type.csv"
    aicpu_intermediate_detail = "'aicpu_intermediate_{}.csv"
    framework_raw = "framework_raw_{}.csv"
    output_timeline_data = "output_timeline_data_{}.txt"

    def __init__(self):
        super().__init__()
        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._rank_id = self._prof_context.rank_id
        self._dynamic_status = self._prof_context.dynamic_status
        self._init_paths()
        self._init_data_type()

        self._op_detail = None
        self._op_type = None
        self._aicpu_detail = None
        self._framework_raw = None
        self._output_timeline_data = None

    def save(self, data):
        try:
            self._check_input_data(data)
            self._combine_op_and_kernel()
            self._parse_op_detail()
            self._parse_op_type()
            self._parse_aicpu_detail()
            self._parse_framework_raw()

            self._output_timeline_data = self._op_summary[
                self._op_summary["Task Type"] == "AI_CORE"
            ][["Op Name", "Stream ID", "Task Start Time", "Task Duration"]]

            self._write_data()
        except Exception as e:
            logger.error("Failed to save op data: %s", e)

    def _init_paths(self):
        self._aicore_intermediate_detail_path = os.path.join(
            self._output_path, self.aicore_intermediate_detail.format(self._rank_id)
        )
        self._aicore_intermediate_type_path = os.path.join(
            self._output_path, self.aicore_intermediate_type.format(self._rank_id)
        )
        self._aicpu_intermediate_detail_path = os.path.join(
            self._output_path, self.aicpu_intermediate_detail.format(self._rank_id)
        )
        self._framework_raw_path = os.path.join(
            self._output_path, self.framework_raw.format(self._rank_id)
        )
        self._output_timeline_data_path = os.path.join(
            self._output_path, self.output_timeline_data.format(self._rank_id)
        )

    def _init_data_type(self):
        self._op_detail_dt = np.dtype(
            [
                ("full_kernel_name", object),
                ("task_duration", float),
                ("execution_frequency", int),
                ("task_type", object),
            ]
        )

        self._op_type_dt = np.dtype(
            [
                ("kernel_type", object),
                ("total_time", float),
                ("execution_frequency", int),
                ("percent", float),
            ]
        )

        self._aicpu_detail_dt = np.dtype(
            [
                ("serial_number", int),
                ("kernel_type", object),
                ("total_time", float),
                ("dispatch_time", float),
                ("execution_time", float),
                ("run_start", float),
                ("run_end", float),
            ]
        )

        self._framwork_raw_dt = np.dtype(
            [
                ("task_id", int),
                ("stream_id", int),
                ("block_dim", int),
                ("full_kernel_name", object),
                ("op_name", object),
                ("kernel_name", object),
                ("kernel_type", object),
                ("subgraph", object),
                ("op_info", object),
                ("model_id", int),
                ("task_type", object),
            ]
        )

        self._output_timeline_data_header = [
            "kernel_name",
            "stream_id",
            "start_time(us)",
            "duration(ms)",
        ]

    def _check_input_data(self, data):
        self._op_summary = data.get("op_summary", [])
        self._op_statistic = data.get("op_statistic", [])
        self._launch_ops = data.get("launch_ops", [])

        self._aclnn_status = bool(self._launch_ops)

        if not self._op_summary or not isinstance(self._op_summary, np.ndarray):
            raise ValueError("op_summary is empty or not a numpy array")

        if self._op_summary.shape[0] == 0:
            raise ValueError("op_summary is empty")

        if not self._op_statistic or not isinstance(self._op_statistic, np.ndarray):
            raise ValueError("op_statistic is empty or not a numpy array")

        if self._op_statistic.shape[0] == 0:
            raise ValueError("op_statistic is empty")

    def _combine_op_and_kernel(self):
        op_names = np.char.split(self._op_summary["Op Name"].astype(str), sep="/")
        self._full_kernel_name = self._op_summary["Op Name"].copy()
        self._op_name = self._op_summary["Op Name"].copy()
        self._kernel_name = np.array([x[-1] for x in op_names], dtype=object)
        self._sub_graph = np.array([x[0] for x in op_names], dtype=object)

        if self._launch_ops and len(self._launch_ops) != len(self._op_summary):
            logger.error(
                "launch_ops size [%d] not match op_summary size [%d]",
                len(self._launch_ops),
                len(self._op_summary),
            )
            self._launch_ops = []

        for index, launch_op in enumerate(self._launch_ops):
            if launch_op:
                self._op_name[index] = launch_op
                self._kernel_name[index] = self._full_kernel_name[index]
                self._full_kernel_name[index] = (
                    f"{launch_op}/{self._full_kernel_name[index]}"
                )
                self._sub_graph[index] = launch_op.split("/")[0]

    def _parse_op_detail(self):
        if self._aclnn_status:
            self._op_detail = np.empty(
                (len(self._op_summary),), dtype=self._op_detail_dt
            )
            self._op_detail["task_type"] = self._op_summary["Task Type"]
            self._op_detail["execution_frequency"] = np.ones(
                len(self._op_summary), dtype=int
            )
            self._op_detail["task_duration"] = self._op_summary["Task Duration"]
            self._op_detail["full_kernel_name"] = self._full_kernel_name
        else:
            groups, index, inverse, counts = np.unique(
                self._op_summary["Op Name"],
                return_index=True,
                return_inverse=True,
                return_counts=True,
            )

            self._op_detail = np.empty((len(groups),), dtype=self._op_detail_dt)
            self._op_detail["full_kernel_name"] = groups
            self._op_detail["task_type"] = self._op_summary[index]["Task Type"]

            task_duration_sum = np.bincount(
                inverse, weights=self._op_summary["Task Duration"]
            )
            self._op_detail["task_duration"] = np.divide(
                task_duration_sum,
                np.bincount(inverse, minlength=len(groups)),
                out=np.zeros_like(task_duration_sum),
                where=np.bincount(inverse) != 0,
            )
            self._op_detail["execution_frequency"] = counts

    def _parse_op_type(self):
        groups, _, inverse, _ = np.unique(
            self._op_statistic["Op Type"],
            return_index=True,
            return_inverse=True,
            return_counts=True,
        )

        self._op_type = np.empty((len(groups),), dtype=self._op_type_dt)
        self._op_type["kernel_type"] = groups
        self._op_type["total_time"] = np.bincount(
            inverse, weights=self._op_statistic["Total Time"]
        )
        self._op_type["execution_frequency"] = np.bincount(
            inverse, weights=self._op_statistic["Count"]
        )

        total_time_sum = np.sum(self._op_statistic["Total Time"])
        self._op_type["percent"] = (
            self._op_type["total_time"] / total_time_sum if total_time_sum != 0 else 0
        )

    def _parse_aicpu_detail(self):
        aicpu_op_summary = self._op_summary[self._op_summary["Task Type"] == "AI_CPU"]
        self._aicpu_detail = np.empty(
            (len(aicpu_op_summary),), dtype=self._aicpu_detail_dt
        )

        self._aicpu_detail["serial_number"] = np.arange(1, len(aicpu_op_summary) + 1)
        self._aicpu_detail["kernel_type"] = aicpu_op_summary["Op Type"]
        self._aicpu_detail["dispatch_time"] = aicpu_op_summary["Task Wait Time"]
        self._aicpu_detail["execution_time"] = aicpu_op_summary["Task Duration"]
        self._aicpu_detail["run_start"] = aicpu_op_summary["Task Start Time"]

        self._aicpu_detail["total_time"] = (
            self._aicpu_detail["dispatch_time"] + self._aicpu_detail["execution_time"]
        )
        self._aicpu_detail["run_end"] = (
            self._aicpu_detail["run_start"] + self._aicpu_detail["total_time"]
        )

    def _parse_framework_raw(self):
        if self._dynamic_status or self._aclnn_status:
            index = np.arange(self._op_summary.shape[0])
        else:
            _, index, _, _ = np.unique(
                self._op_summary["Op Name"],
                return_index=True,
                return_inverse=True,
                return_counts=True,
            )

        self._framework_raw = np.empty((len(index),), dtype=self._framwork_raw_dt)

        self._framework_raw["task_id"] = self._op_summary[index]["Task ID"]
        self._framework_raw["stream_id"] = self._op_summary[index]["Stream ID"]
        self._framework_raw["full_kernel_name"] = self._full_kernel_name[index]
        self._framework_raw["op_name"] = self._op_name[index]
        self._framework_raw["kernel_name"] = self._kernel_name[index]
        self._framework_raw["kernel_type"] = self._op_summary[index]["Op Type"]
        self._framework_raw["subgraph"] = self._sub_graph[index]
        self._framework_raw["op_info"] = [
            self._op_info_analyse(x) for x in self._op_summary[index]
        ]
        self._framework_raw["model_id"] = self._op_summary[index]["Model ID"]
        self._framework_raw["task_type"] = self._op_summary[index]["Task Type"]

    def _op_info_analyse(self, row):
        if not row["Input Shapes"]:
            return ""

        input_shapes = row["Input Shapes"].replace('"', "").split(";")
        input_data_types = row["Input Data Types"].replace("_", "").split(";")
        input_formats = row["Input Formats"].replace("_", "").split(";")
        output_shapes = row["Output Shapes"].replace('"', "").split(";")
        output_data_types = row["Output Data Types"].replace("_", "").split(";")
        output_formats = row["Output Formats"].replace("_", "").split(";")

        op_info = {}

        for i, shape in enumerate(input_shapes):
            if shape:
                op_info[f"Input_{i}"] = {
                    "format": input_formats[i],
                    "data_type": input_data_types[i],
                    "shape": shape,
                }

        for i, shape in enumerate(output_shapes):
            if shape:
                op_info[f"Output_{i}"] = {
                    "format": output_formats[i],
                    "data_type": output_data_types[i],
                    "shape": shape,
                }

        return json.dumps(op_info)

    def _write_data(self):
        # aicore intermediate detail
        FileManager.create_csv_file(
            self._aicore_intermediate_detail_path,
            self._op_detail.tolist(),
            self._op_detail_dt.names,
        )
        # aicore intermediate type
        FileManager.create_csv_file(
            self._aicore_intermediate_type_path,
            self._op_type.tolist(),
            self._op_type_dt.names,
        )
        # aicpu intermediate detail
        FileManager.create_csv_file(
            self._aicpu_intermediate_detail_path,
            self._aicpu_detail.tolist(),
            self._aicpu_detail_dt.names,
        )
        # framework raw
        FileManager.create_csv_file(
            self._framework_raw_path,
            self._framework_raw.tolist(),
            self._framwork_raw_dt.names,
        )
        # output timeline data
        FileManager.create_csv_file(
            self._output_timeline_data_path,
            self._output_timeline_data.tolist(),
            self._output_timeline_data_header,
        )
