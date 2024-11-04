# Copyright 2022-2024 Huawei Technologies Co., Ltd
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
"""Profiler Info"""
import os
from typing import Dict

from mindspore import log as logger
from mindspore.version import __version__ as ms_version
from mindspore.profiler.common.singleton import Singleton
from mindspore.profiler.common.file_manager import FileManager


@Singleton
class ProfilerInfo:
    """
    Profiler Info
    This class is used to record profiler information.

    Example:
    {
        "profiler_parameters": {
        },
        "ms_profiler_info": {
            "start_collect_syscnt": xxx,
            "start_collect_clock_time": xxx,
        },
        "cann_profiler_info": {
        },
        "analysis_cost_time": {
        },
        "ms_version": "x.x.x",
    }
    """

    PROFILER_INFO_FILE = "profiler_info_{}.json"
    PROFILER_PARAMETERS = "profiler_parameters"
    MS_PROFILER_INFO = "ms_profiler_info"
    CANN_PROFILER_INFO = "cann_profiler_info"
    ANALYSIS_COST_TIME = "analysis_cost_time"
    MS_VERSION = "ms_version"

    def __init__(self):
        self._profiler_info = {
            self.PROFILER_PARAMETERS: {},
            self.MS_PROFILER_INFO: {},
            self.CANN_PROFILER_INFO: {},
            self.ANALYSIS_COST_TIME: {},
            self.MS_VERSION: ms_version,
        }

    @property
    def profiler_parameters(self) -> Dict[str, str]:
        return self._profiler_info[self.PROFILER_PARAMETERS]

    @profiler_parameters.setter
    def profiler_parameters(self, value: dict):
        self._profiler_info[self.PROFILER_PARAMETERS] = value

    @property
    def analysis_cost_time(self) -> Dict[str, str]:
        return self._profiler_info[self.ANALYSIS_COST_TIME]

    @analysis_cost_time.setter
    def analysis_cost_time(self, value: dict):
        self._profiler_info[self.ANALYSIS_COST_TIME] = value

    @property
    def ms_profiler_info(self) -> Dict[str, str]:
        return self._profiler_info[self.MS_PROFILER_INFO]

    @ms_profiler_info.setter
    def ms_profiler_info(self, value: dict):
        self._profiler_info[self.MS_PROFILER_INFO] = value

    def save(self, output_path: str, rank_id: int):
        if not output_path:
            logger.warning("Output path is empty, please check the output path.")
            return

        FileManager.create_json_file(
            output_file_path=os.path.join(
                output_path, self.PROFILER_INFO_FILE.format(rank_id)
            ),
            json_data=self._profiler_info,
            indent=4,
        )
