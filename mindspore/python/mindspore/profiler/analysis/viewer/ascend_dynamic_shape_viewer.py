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
from mindspore.profiler.common.path_manager import PathManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendDynamicShapeViewer(BaseViewer):
    """
    The viewer for dynamic shape data.
    """

    dynamic_shape_info = "dynamic_shape_info_{}.json"
    OP_NAME_INDEX = 3
    SHAPE_INFO_START_INDEX = 8

    def __init__(self):
        super().__init__()
        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._rank_id = self._prof_context.rank_id
        self._all_op_exe_time = defaultdict(list)
        self._op_shape_info = defaultdict(list)
        self._op_info = dict()
        self._op_type_exe_time = defaultdict(list)
        self._exe_time_and_shape_detail = defaultdict(dict)
        self._dynamic_shape_info = defaultdict(list)
        self._indent = None if self._prof_context.pretty_json else 1
        self._step = 0

    def save(self, data):
        try:
            self._check_input_data(data)
            self._parse_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save dynamic shape data: %s", e)

    def _check_input_data(self, data):
        self._op_summary = data.get("op_summary", [])
        if not self._op_summary or not isinstance(self._op_summary, np.ndarray):
            raise ValueError("op_summary is empty or not a numpy array")

    def _parse_data(self):
        self._get_total_step_num()
        for op_name in self._exe_time_and_shape_detail:
            if (
                self._exe_time_and_shape_detail[op_name]["op_exe_occurrences"]
                == self._step
            ):
                self._op_info[op_name] = self._exe_time_and_shape_detail.get(op_name)

        for op_name, op_detail in self._op_info.items():
            op_type = op_name.split("-", maxsplit=1)[0]
            item = {op_name: op_detail}
            self._dynamic_shape_info[op_type].append(item)

        self._op_info["op_type"] = dict()
        for op_name in self._op_info:
            if op_name != "op_type":
                op_type = op_name.split("-")[0]
                self._op_type_exe_time[op_type].append(self._all_op_exe_time[op_name])

        for op_type in self._op_type_exe_time:
            if self._op_type_exe_time[op_type]:
                self._op_info.get("op_type", {})[op_type] = (
                    np.around(
                        np.sum(self._op_type_exe_time[op_type], axis=0, dtype="float")
                        / len(self._op_type_exe_time[op_type]),
                        4,
                    )
                ).tolist()
        self._dynamic_shape_info["op_type"] = self._op_info.get("op_type")

    def _get_total_step_num(self):
        self._get_dynamic_shape_info()
        all_exe_occurrences = list()
        for op_name in self._all_op_exe_time:
            op_shape = self._op_shape_info.get(op_name)
            op_exe_time_list = self._all_op_exe_time.get(op_name)
            if not op_shape:
                continue
            if len(op_shape) == len(op_exe_time_list):
                self._exe_time_and_shape_detail[op_name][
                    "op_exe_time"
                ] = op_exe_time_list
                self._exe_time_and_shape_detail[op_name]["op_shape"] = op_shape
                self._exe_time_and_shape_detail[op_name]["op_exe_occurrences"] = len(
                    op_exe_time_list
                )
                all_exe_occurrences.append(len(op_exe_time_list))
        self._step = max(set(all_exe_occurrences), key=all_exe_occurrences.count)

    def _get_dynamic_shape_info(self):
        self._analyse_op_execute_time()
        framework_file_path = os.path.join(
            self._output_path, f"framework_raw_{self._rank_id}.csv"
        )

        PathManager.check_directory_path_readable(framework_file_path)
        with open(framework_file_path, "r") as f_obj:
            framework_info = f_obj.readlines()[1:]
            for line_info in framework_info:
                line_info = line_info.strip("\n").split(",")
                op_name = line_info[self.OP_NAME_INDEX].split("/")[-1]
                shape_info = ",".join(line_info[self.SHAPE_INFO_START_INDEX :]).replace(
                    '"', ""
                )
                self._op_shape_info[op_name].append(shape_info)

    def _analyse_op_execute_time(self):
        """Obtain the execution time of aicpu operator and aicore operator."""
        timeline_info = defaultdict(list)
        for row in self._op_summary:
            key = row["Op Name"].split("/")[-1]
            timeline_info[key].append(row["Task Duration"])

        self._all_op_exe_time = timeline_info

    def _write_data(self):
        if not self._dynamic_shape_info:
            logger.warning("AscendDynamicShapeViewer no dynamic shape info to write")
            return

        FileManager.create_json_file(
            self._output_path,
            self._dynamic_shape_info,
            self.dynamic_shape_info.format(self._rank_id),
            self._indent,
        )
