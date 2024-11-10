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
import os
from mindspore import log as logger
from mindspore.common.api import _pynative_executor
from mindspore.profiler.common.registry import PROFILERS
from mindspore.profiler.common.constant import DeviceTarget
from mindspore.profiler.platform.base_profiler import BaseProfiler
from mindspore.profiler.common.profiler_context import ProfilerContext
from mindspore.profiler.common.util import no_exception_func
from mindspore._checkparam import args_type_check
from mindspore.profiler.common.path_manager import PathManager
from mindspore.profiler.common.process_pool import ProfProcessPool
from mindspore.profiler.profiler_interface import ProfilerInterface
from mindspore.profiler.platform.npu_profiler import NPUProfilerAnalysis

class RefactorProfiler:
    def __init__(self, **kwargs) -> None:
        self._prof_context: ProfilerContext = ProfilerContext(**kwargs)
        self._has_started: bool = False
        ProfilerInterface.init()
        if self._prof_context.start_profile:
            self.start()
    
    def start(self) -> None:
        if not self._has_started:
            self._has_started = True
        else:
            logger.error("The profiler has already started. Do not turn on again in the open state.")
            return
        ProfilerInterface.init()
        ProfilerInterface.start()

    def stop(self) -> None:
        if self._has_started:
            self._has_started = False
        else:
            logger.error("The profiler has not started. Do not turn off again in the closed state.")
            return
        ProfilerInterface.stop()

    def analyse(self) -> None:
        ProfilerInterface.stop()
        ProfilerInterface.analyse()
        ProfilerInterface.finalize()

    @classmethod
    def offline_analyse(cls, path: str) -> None:
        NPUProfilerAnalysis.offline_analyse(path)

    def step(self) -> None:
        pass

    def __enter__(self) -> None:
        pass

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        pass

    def __del__(self):
        pass


class NewProfiler:
    """
    Refactor profiler
    """

    def __init__(self, **kwargs) -> None:
        self._prof_context: ProfilerContext = ProfilerContext(**kwargs)
        self._has_started: bool = False
        # initialize cpu profiler
        self._cpu_profiler: BaseProfiler = PROFILERS.modules.get(
            DeviceTarget.CPU.value
        )()

        # initialize device profiler according to device target
        self._device_profiler: BaseProfiler = None
        if self._prof_context.device_target != DeviceTarget.CPU.value:
            self._device_profiler = PROFILERS.modules.get(
                self._prof_context.device_target
            )()

        if self._prof_context.start_profile:
            self._has_started = True
            self.start()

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

    @args_type_check(pretty=bool, step_list=list, mode=str)
    def analyse(
        self, pretty=False, step_list=None, mode="sync"
    ) -> None:
        """
        Collect and analyze training performance data, support calls during and after training. The example shows above.

        Args:
            pretty (bool, optional): Whether to pretty json files. Default: ``False``.
            step_list (list, optional): A list of steps that need to be analyzed. Default: ``None``.
                By default, all steps will be analyzed.
            mode (str, optional): Analysis mode, it must be one of ["sync", "async"]. Default: ``sync``.

                - sync: analyse data in current process, it will block the current process.
                - async: analyse data in subprocess, it will not the current process.Since the parsing process
                  will take up extra CPU resources, please enable this mode according to the actual resource situation.

        """
        self._device_profiler.analyse()

    @no_exception_func()
    @args_type_check(op_name=str, device_id=int)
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
    @no_exception_func()
    @args_type_check(path=str, pretty=bool, step_list=list)
    def offline_analyse(cls, path: str, pretty=False, step_list=None, data_simplification=False) -> None:
        """
        Analyze training performance data offline, which is invoked after performance data collection is completed.

        Args:
            path (str): The profiling data path which need to be analyzed offline.
                There needs to be a profiler directory in this path.
            pretty (bool, optional): Whether to pretty json files. Default: ``False``.
            step_list (list, optional): A list of steps that need to be analyzed. Default: ``None``.
                By default, all steps will be analyzed.
            data_simplification (bool, optional): Whether to enable data simplification. Default: ``True``.

        Examples:
            1. Single-device scenario:
            {path}
            ├── ASCEND_PROFILER_OUTPUT/
            ├── FRAMEWORK/
            └── PROF_{timestamp}/

            2. Multi-device scenario (rank 0 and rank 1):
            {path}
            ├── {}_ascend_ms/  # rank 0
            │   ├── ASCEND_PROFILER_OUTPUT/
            │   ├── FRAMEWORK/
            │   └── PROF_{}/
            └── {}_ascend_ms/  # rank 1

        >>> from mindspore import Profiler
        >>> Profiler.offline_analyse("./profiling_path")
        """
        real_path = PathManager.get_realpath(path)
        PathManager.check_input_directory_path(real_path)
        profiler_path_list = PathManager.get_profiler_parent_path_list(real_path)

        if not profiler_path_list:
            msg = ("Invalid profiler data path. The path should contain either a single _ascend_ms "
                   "directory or multiple _ascend_ms_X directories.")
            raise RuntimeError(msg)

        # Start Multiprocess offline analyse
        process_number = min(os.cpu_count() // 2, len(profiler_path_list))
        with ProfProcessPool(processes=process_number, start_method='fork', daemon=False) as pool:
            for idx, profiler_path in enumerate(profiler_path_list):
                profiler = PROFILERS.modules.get(DeviceTarget.ASCEND.value)()
                pool.apply_async(profiler.analyse, args=(profiler_path, pretty, "sync", step_list))
