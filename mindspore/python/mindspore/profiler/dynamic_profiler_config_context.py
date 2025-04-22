# Copyright 2022-2023 Huawei Technologies Co., Ltd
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
"""Dynamic Profile config context"""
import json

from mindspore import log as logger
from mindspore.profiler.common.constant import (
    ProfilerActivity,
    ProfilerLevel,
    AicoreMetrics,
    ExportType,
)

class DynamicProfilerConfigContext:
    """
    Data class for dynamic profile config context.
    """
    def __init__(self, json_data):
        self._start_step = -1
        self._stop_step = -1
        self._aic_metrics = -1
        self._profiler_level = 0
        self._analyse_mode = -1
        self._activities = 0
        self._export_type = 0
        self._profile_memory = False
        self._mstx = False
        self._parallel_strategy = False
        self._with_stack = False
        self._data_simplification = True
        self._is_valid = False
        self._parse(json_data)
        self._check_params_type()
        self._json_dict = self.to_dict()

    def _parse(self, json_data):
        """ Parse the given JSON data and initialize the attributes of the class based on its content."""
        self._start_step = json_data.get("start_step", -1)
        self._stop_step = json_data.get("stop_step", -1)
        self._aic_metrics = json_data.get("aic_metrics", -1)
        self._profiler_level = json_data.get("profiler_level", 0)
        self._analyse_mode = json_data.get("analyse_mode", -1)
        self._activities = json_data.get("activities", 0)
        self._export_type = json_data.get("export_type", 0)
        self._profile_memory = json_data.get("profile_memory", False)
        self._mstx = json_data.get("mstx", False)
        self._parallel_strategy = json_data.get("parallel_strategy", False)
        self._with_stack = json_data.get("with_stack", False)
        self._data_simplification = json_data.get("data_simplification", True)
        self._is_valid = json_data.get("is_valid", False)
    def _check_params_type(self):
        """ Check and enforce parameter types with lower complexity."""
        # Define a parameter check rule. {Parameter name: (expected type, default value)}
        param_rules = {
            '_start_step': (int, -1),
            '_stop_step': (int, -1),
            '_aic_metrics': (int, -1),
            '_profiler_level': (int, 0),
            '_analyse_mode': (int, -1),
            '_activities': (int, 0),
            '_export_type': (int, 0),
            '_profile_memory': (bool, False),
            '_mstx': (bool, False),
            '_parallel_strategy': (bool, False),
            '_with_stack': (bool, False),
            '_data_simplification': (bool, True),
            '_is_valid': (bool, False)
        }

        def _is_valid_type(value, expected_type):
            """Helper method for type checking."""
            if expected_type is int and isinstance(value, bool):
                return False
            return isinstance(value, expected_type)

        for param, (expected_type, default) in param_rules.items():
            value = getattr(self, param)
            if not _is_valid_type(value, expected_type):
                logger.warning(
                    f"{param[1:]} should be {expected_type.__name__} type, "
                    f"will be reset to {default}."
                )
                setattr(self, param, default)

    @property
    def start_step(self):
        """ Get start step value."""
        return self._start_step

    @property
    def stop_step(self):
        """ Get stop step value."""
        return self._stop_step

    @property
    def is_valid(self):
        """ Get json valid value."""
        return self._is_valid

    @is_valid.setter
    def is_valid(self, value):
        """ Set json valid value."""
        self._is_valid = value

    @property
    def analyse_mode(self):
        """ Get analyse mode value."""
        return self._convert_analyse_mode(self._analyse_mode)

    @property
    def vars(self):
        """ Get all values in DynamicProfilerConfigContext."""
        not_supported_args = ['_is_valid']
        res = {}
        for key, value in self.__dict__.items():
            if key not in not_supported_args:
                res[key.replace('_', '', 1)] = value
        return res

    @property
    def args(self):
        """ Get all args in DynamicProfilerConfigContext."""
        self._profiler_level = self._convert_profiler_level(self._profiler_level)
        self._activities = self._convert_activities(self._activities)
        self._aic_metrics = self._convert_aic_metrics(self._aic_metrics)
        self._export_type = self._convert_export_type(self._export_type)
        not_supported_args = ['_start_step', '_stop_step', '_analyse_mode', '_is_valid']
        res = {}
        for key, value in self.__dict__.items():
            if key not in not_supported_args:
                res[key.replace('_', '', 1)] = value
        return res

    def to_dict(self):
        """Convert the instance attributes to a dictionary."""
        return {
            "start_step": self._start_step,
            "stop_step": self._stop_step,
            "aic_metrics": self._aic_metrics,
            "profiler_level": self._profiler_level,
            "analyse_mode": self._analyse_mode,
            "activities": self._activities,
            "export_type": self._export_type,
            "profile_memory": self._profile_memory,
            "mstx": self._mstx,
            "parallel_strategy": self._parallel_strategy,
            "with_stack": self._with_stack,
            "data_simplification": self._data_simplification,
            "is_valid": self._is_valid
        }

    def to_bytes(self) -> bytes:
        """ Convert a dictionary to a byte sequence."""
        cfg_json_str = json.dumps(self._json_dict)
        # Encode the JSON string as a byte sequence (using UTF-8 encoding)
        return cfg_json_str.encode("utf-8")

    @classmethod
    def from_bytes(cls, bytes_shm):
        """ Convert a byte sequence back to a dictionary."""
        try:
            json_string = bytes_shm.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Failed to decode bytes to UTF-8 string.")

        try:
            json_data = json.loads(json_string)
        except json.JSONDecodeError:
            raise ValueError("Failed to parse JSON string.")
        return json_data

    def _convert_analyse_mode(self, analyse_mode: int) -> str:
        """ Convert analyse_mode to real args in Profiler."""
        if analyse_mode == 0:
            return 'sync'
        if analyse_mode == 1:
            return 'async'
        return None

    def _convert_profiler_level(self, profiler_level: int) -> ProfilerLevel:
        """ Convert profiler_level to real args in Profiler."""
        if profiler_level == -1:
            return ProfilerLevel.LevelNone
        if profiler_level == 0:
            return ProfilerLevel.Level0
        if profiler_level == 1:
            return ProfilerLevel.Level1
        if profiler_level == 2:
            return ProfilerLevel.Level2
        return ProfilerLevel.Level0

    def _convert_activities(self, activities: int) -> list[ProfilerActivity]:
        """ Convert activities to real args in Profiler."""
        if activities == 0:
            return [ProfilerActivity.CPU, ProfilerActivity.NPU]
        if activities == 1:
            return [ProfilerActivity.CPU]
        if activities == 2:
            return [ProfilerActivity.NPU]
        return [ProfilerActivity.CPU, ProfilerActivity.NPU]

    def _convert_aic_metrics(self, aic_metrics: int) -> AicoreMetrics:
        """ Convert aic_metrics to real args in Profiler."""
        if aic_metrics == -1:
            return AicoreMetrics.AiCoreNone
        if aic_metrics == 0:
            return AicoreMetrics.PipeUtilization
        if aic_metrics == 1:
            return AicoreMetrics.ArithmeticUtilization
        if aic_metrics == 2:
            return AicoreMetrics.Memory
        if aic_metrics == 3:
            return AicoreMetrics.MemoryL0
        if aic_metrics == 4:
            return AicoreMetrics.MemoryUB
        if aic_metrics == 5:
            return AicoreMetrics.ResourceConflictRatio
        if aic_metrics == 6:
            return AicoreMetrics.L2Cache
        if aic_metrics == 7:
            return AicoreMetrics.MemoryAccess
        return AicoreMetrics.AiCoreNone

    def _convert_export_type(self, export_type: int) -> list[ExportType]:
        """ Convert export_type to real args in Profiler."""
        if export_type == 0:
            return [ExportType.Text]
        if export_type == 1:
            return [ExportType.Db]
        if export_type == 2:
            return [ExportType.Text, ExportType.Db]
        return [ExportType.Text]
