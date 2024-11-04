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
from mindspore import log as logger
from mindspore.common.api import _pynative_executor
from mindspore.profiler.common.registry import PROFILERS
from mindspore.profiler.common.constant import DeviceTarget
from mindspore.profiler.platform.base_profiler import BaseProfiler
from mindspore.profiler.common.profiler_context import ProfilerContext


class ProfilerInterface:
    """
    Profiler interface
    """

    cpu_profiler: BaseProfiler = None
    device_profiler: BaseProfiler = None
    is_initialized: bool = False

    @classmethod
    def init(cls):
        if cls.is_initialized:
            return
        
        prof_context = ProfilerContext()
        cls.cpu_profiler = PROFILERS.modules.get(DeviceTarget.CPU.value)()
        
        if prof_context.device_target != DeviceTarget.CPU.value:
            cls.device_profiler = PROFILERS.modules.get(prof_context.device_target)()
        cls.is_initialized = True

    @classmethod
    def start(cls):
        if cls.cpu_profiler is None:
            logger.warning("ProfilerInterface start failed, CpuProfiler is not initialized.")
            return
        
        if cls.device_profiler is None:
            logger.warning("ProfilerInterface start failed, DeviceProfiler is not initialized.")
            return
        
        cls.cpu_profiler.start()
        cls.device_profiler.start()
        
    @classmethod
    def stop(cls):
        if cls.cpu_profiler is None:
            logger.warning("ProfilerInterface stop failed, CpuProfiler is not initialized.")
            return
        
        if cls.device_profiler is None:
            logger.warning("ProfilerInterface stop failed, DeviceProfiler is not initialized.")
            return
        
        _pynative_executor.sync()

        cls.cpu_profiler.stop()
        cls.device_profiler.stop()

    @classmethod
    def analyse(cls):
        if cls.device_profiler is None:
            logger.warning("ProfilerInterface analyse failed, DeviceProfiler is not initialized.")
            return

        cls.device_profiler.analyse()

    @classmethod
    def finalize(cls):        
        cls.device_profiler.finalize()
        cls.cpu_profiler = None
        cls.device_profiler = None
        cls.is_initialized = False

