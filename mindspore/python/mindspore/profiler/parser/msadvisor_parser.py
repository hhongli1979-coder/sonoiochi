# Copyright 2022-2022 Huawei Technologies Co., Ltd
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
"""
Msadvisor AICPU model parser.
"""

import os
import shutil
import json
from mindspore.profiler.common.validator.validate_path import validate_and_normalize_path


MIN_TO_US = 60000000  # 1 min to us
MS_TO_US = 1000  # 1 ms to us
AICPU_STREAM_ID = 9000  # aicpu stream id in profiler


class Reformator:
    """
    Data format conversion for msadvisor AICPU model.
    """
    def __init__(self, job_id, output_path, rank_id):
        self._job_id, self._device_id = job_id.split("/")
        self._output_path = output_path
        self._aicore_path = ""
        self._aicpu_path = ""
        self._rank_id = rank_id
        self._time_start = 0
        self._time_end = 0

    @staticmethod
    def check_clear_make_dir(dir_path):
        """
        check if dir exists, then clear the dir and make a new dir.

        Return:
            dir_path(str): new dir path.
        """
        dir_path = validate_and_normalize_path(dir_path)
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
        os.makedirs(dir_path)
        return dir_path

    @staticmethod
    def aicore_format(aicore_info, tid):
        """
        change aicore and aicpu operation to the same format.

        Args:
            aicore_info(str): aicore info read from aicore file created by profiler.
            tid(int): task id of aicore operation.

        Return:
            op(list): new format of aicore operation.
        """
        op = aicore_info.split(",")
        op = [op[0], op[2], op[3], op[1], tid, "AI_CORE"]
        return op

    @staticmethod
    def aicpu_format(aicpu_info, tid):
        """
        change aicore and aicpu operation to the same format.

        Args:
            aicpu_info(str): aicpu info read from aicpu file created by profiler.
            tid(int): task id of aicpu operation.

        Return:
            op(list): new format of aicpu operation.
        """
        op = aicpu_info.split(",")
        op = [op[1], op[5], op[4], AICPU_STREAM_ID, tid, "AI_CPU"]
        return op

    @staticmethod
    def generate_json(op):
        """
        generate dict of operation information which be dumped into json file.

        Args:
            op(list): list of operation information.

        Return:
            op(dict): dict of operation information which can be dumped into json file.
        """
        name = op[0]
        dur = float(op[2]) * MS_TO_US
        sid = float(op[3])
        tid = int(op[4]) - 1
        task_type = op[5]
        if task_type == "AI_CORE":
            pid = 0
            ts = float(op[1]) * MS_TO_US
        elif task_type == "AI_CPU":
            pid = 1
            ts = float(op[1])
        else:
            return
        op = {"name": name, "pid": pid, "ts": ts, "dur": dur,
              "args": {"Task Type": task_type, "Stream Id": sid, "Task Id": tid}, "ph": "X"}
        return op

    def get_input_file(self):
        """
        get aicore and aicpu information file from specific path and rank id.
        """
        for file in os.listdir(self._output_path):
            if "output_timeline_data_{}.txt".format(self._rank_id) == file:
                file = os.path.join(self._output_path, file)
                file = validate_and_normalize_path(file)
                self._aicore_path = file
            elif "aicpu_intermediate_{}.csv".format(self._rank_id) == file:
                file = os.path.join(self._output_path, file)
                file = validate_and_normalize_path(file)
                self._aicpu_path = file

    def get_output_file(self):
        """
        get output path needed by msadvisor and created dir.
        """
        msprof_file = os.path.join(self._output_path, "msadvisor")
        msprof_file = os.path.join(msprof_file, self._device_id)
        msprof_file = os.path.join(msprof_file, "profiling")
        msprof_file = Reformator.check_clear_make_dir(msprof_file)
        msprof_file = os.path.join(msprof_file, self._job_id)
        msprof_file = os.path.join(msprof_file, "device_0/timeline")
        msprof_file = validate_and_normalize_path(msprof_file)
        os.makedirs(msprof_file)
        msprof_file = os.path.join(msprof_file, "task_time_0_1_1.json")
        self._output_path = msprof_file

    def write_aicore(self):
        """
        read aicore information from file created by profiler and generate new file needed by msadvisor.
        """
        aicore_file = self._aicore_path
        output_file = self._output_path

        with open(output_file, "w") as output_file:
            output_file.write("[")
            with open(aicore_file, "r") as aicore_file:
                for tid, aicore in enumerate(aicore_file):
                    if tid == 0:
                        continue
                    op = Reformator.aicore_format(aicore, tid)
                    op = Reformator.generate_json(op)
                    if tid == 1:
                        self._time_start = op.get("ts")
                    if op.get("ts") - self._time_start > 1*MIN_TO_US or op.get('args').get("Task Id") > 10000:
                        self._time_end = op.get("ts")
                        break
                    if tid > 1:
                        output_file.write(",")
                    json.dump(op, output_file)

    def write_aicpu(self):
        """
        read aicpu information from file created by profiler and write into new file needed by msadvisor.
        """
        aicpu_file = self._aicpu_path
        output_file = self._output_path

        with open(output_file, "a") as output_file:
            with open(aicpu_file, "r") as aicpu_file:
                for tid, aicpu in enumerate(aicpu_file):
                    if tid == 0:
                        continue
                    op = Reformator.aicpu_format(aicpu, tid)
                    op = Reformator.generate_json(op)
                    if op.get("ts") > self._time_end:
                        break
                    output_file.write(",")
                    json.dump(op, output_file)
                output_file.write("]")

    def reformat(self):
        """
        interface to call all function in the class. Generated data for AiCpu model in Msadvisor.
        """
        self.get_input_file()
        self.get_output_file()
        self.write_aicore()
        self.write_aicpu()
        