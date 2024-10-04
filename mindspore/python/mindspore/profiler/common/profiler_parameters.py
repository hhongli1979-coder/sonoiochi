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
# ===========================================================================
from typing import Dict

from mindspore import log as logger
from mindspore.profiler.common.constant import ProfilerLevel


class ProfilerParameters:
    # key: Parameter name, value: (type, default value)
    PARAMS: Dict[str, tuple] = {
        "output_path": (str, "./data"),
        "profiler_level": (ProfilerLevel, ProfilerLevel.Level0),
        "op_time": (bool, True),
        "profile_communication": (bool, False),
        "profile_memory": (bool, False),
        "parallel_strategy": (bool, False),
        "start_profile": (bool, True),
        "aicore_metrics": (int, 0),
        "l2_cache": (bool, False),
        "hbm_ddr": (bool, False),
        "pcie": (bool, False),
        "sync_enable": (bool, True),
        "data_process": (bool, False),
        "timeline_limit": (int, 500),
        "profile_framework": (str, "all"),
        "with_stack": (bool, False),
        "data_simplification": (bool, True),
    }

    AICORE_METRICS_DICT: Dict[int, str] = {
        0: "ArithmeticUtilization",
        1: "PipeUtilization",
        2: "Memory",
        3: "MemoryL0",
        4: "ResourceConflictRatio",
        5: "MemoryUB",
        6: "L2Cache",
        -1: "None",
    }

    TYPE_INDEX = 0
    VALUE_INDEX = 1
    ENABLE_STATUS = "on"
    DISABLE_STATUS = "off"

    def __init__(self, **kwargs):
        # Initialize parameters with kwargs
        for param, (_, default_value) in self.PARAMS.items():
            setattr(self, param, kwargs.get(param, default_value))

        self._check_params_type()

    def _check_params_type(self) -> None:
        for key, value in self.__dict__.items():
            if key in ProfilerParameters.PARAMS:
                if not isinstance(
                    value,
                    ProfilerParameters.PARAMS[key][ProfilerParameters.TYPE_INDEX],
                ):
                    logger.warning(
                        f"For Profiler, the type of {key} should be "
                        f"{ProfilerParameters.PARAMS[key][ProfilerParameters.TYPE_INDEX]}, "
                        f"but got {type(value)}, reset to "
                        f"{ProfilerParameters.PARAMS[key][ProfilerParameters.VALUE_INDEX]}."
                    )
                    setattr(
                        self,
                        key,
                        ProfilerParameters.PARAMS[key][ProfilerParameters.VALUE_INDEX],
                    )

    def __getattr__(self, name):
        if name in self.PARAMS:
            if name == "aicore_metrics":
                idx = getattr(self, name)
                return self.AICORE_METRICS_DICT.get(idx, "None")
            return getattr(self, name)
        raise AttributeError(f"'{self.__class__.__name__}' has no attribute '{name}'")

    def get_npu_profiler_params(self) -> Dict[str, str]:
        """
        Get NPU profiler parameters for Ascend profiler cpp backend.

        Returns:
            Dict[str, str]: A dictionary of NPU profiler parameters.
        """
        return {
            "output": self.output_path,
            "training_trace": self._get_status(self.op_time),
            "task_trace": self._get_status(self.op_time),
            "aic_metrics": self.AICORE_METRICS_DICT.get(self.aicore_metrics, "None"),
            "aicpu": self._get_status(self.data_process or self.op_time),
            "profile_memory": self._get_status(self.op_time and self.profile_memory),
            "hccl": self._get_status(self.op_time and self.profile_communication),
            "l2_cache": self._get_status(self.l2_cache),
            "hbm_ddr": self._get_status(self.hbm_ddr),
            "pcie": self._get_status(self.pcie),
            "parallel_strategy": self._get_status(self.parallel_strategy),
            "op_time": self._get_status(self.op_time),
            "profile_framework": self.profile_framework,
            "profiler_level": (
                self.profiler_level.value
                if self.profiler_level
                else self.DISABLE_STATUS
            ),
            "with_stack": self._get_status(self.with_stack),
        }

    def _get_status(self, condition):
        return self.ENABLE_STATUS if condition else self.DISABLE_STATUS
