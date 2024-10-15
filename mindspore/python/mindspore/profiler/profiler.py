# Copyright 2020-2024 Huawei Technologies Co., Ltd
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
"""Profiling api file."""
from mindspore import log as logger
from mindspore.common.api import _pynative_executor
from mindspore.profiler.common.registry import PROFILERS
from mindspore.profiler.common.constant import DeviceTarget
from mindspore.profiler.common.constant import ProfilerLevel
from mindspore.profiler.common.profiler_context import ProfilerContext


class NewProfiler:
    """
    Refactor profiler
    """

    def __init__(self, **kwargs) -> None:
        self._prof_context = ProfilerContext(**kwargs)
        self._has_started = False

        # initialize cpu profiler
        self._cpu_profiler = PROFILERS.modules.get(DeviceTarget.CPU.value)()

        # initialize device profiler according to device target
        self._device_profiler = None
        if self._prof_context.device_target != DeviceTarget.CPU.value:
            self._device_profiler = PROFILERS.modules.get(
                self._prof_context.device_target
            )()

    def start(self) -> None:
        """
        Used for Ascend, GPU, start profiling. Profiling can be turned on based on step and epoch.
        """
        if not self._has_started:
            self._has_started = True
        else:
            logger.error(
                "The profiler has already started. Do not turn on again in the open state."
            )
            return

        self._cpu_profiler.start()
        if self._device_profiler:
            self._device_profiler.start()

    def stop(self) -> None:
        """
        Used for Ascend, GPU, stop profiling. Profiling can be turned off based on step and epoch.
        """
        if self._has_started:
            self._has_started = False
        else:
            logger.error(
                "The profiler has not started. Do not turn off again in the closed state."
            )
            return

        # Stop data collection after all operators are executed.
        _pynative_executor.sync()

        self._cpu_profiler.stop()
        if self._device_profiler:
            self._device_profiler.stop()

    def analyse(
        self, offline_path=None, pretty=False, step_list=None, mode="sync"
    ) -> None:
        """
        Collect and analyze training performance data, support calls during and after training. The example shows above.

        Args:
            offline_path (Union[str, None], optional): The data path which need to be analyzed with offline mode.
                Offline mode isused in abnormal exit scenario. This parameter should be set to ``None``
                for online mode. Default: ``None``.
            pretty (bool, optional): Whether to pretty json files. Default: ``False``.
            step_list (list, optional): A list of steps that need to be analyzed. Default: ``None``.
                By default, all steps will be analyzed.
            mode (str, optional): Analysis mode, it must be one of ["sync", "async"]. Default: ``sync``.

                - sync: analyse data in current process, it will block the current process.
                - async: analyse data in subprocess, it will not the current process.Since the parsing process
                  will take up extra CPU resources, please enable this mode according to the actual resource situation.

        """

    def op_analyse(self, op_name, device_id=None) -> None:
        """
        Profiler users can use this interface to obtain operator performance data.

        Args:
            op_name (str or list): The primitive operator name to query.
            device_id (int, optional): ID of the target device. This parameter is optional during network training or
                inference, and users can use device_id parameter to specify which card operator performance data to
                parse. If this interface is used for offline data parsing, Default: ``0`` .
        """

    @classmethod
    def offline_analyse(cls, path: str, pretty=False, step_list=None) -> None:
        """
        Analyze training performance data offline, which is invoked after performance data collection is completed.

        Args:
            path (str): The profiling data path which need to be analyzed offline.
                There needs to be a profiler directory in this path.
            pretty (bool, optional): Whether to pretty json files. Default: ``False``.
            step_list (list, optional): A list of steps that need to be analyzed. Default: ``None``.
                By default, all steps will be analyzed.
        """
        return
