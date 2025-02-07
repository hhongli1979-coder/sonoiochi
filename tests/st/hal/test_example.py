# Copyright 2023 Huawei Technologies Co., Ltd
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
import mindspore.context as context
import mindspore as ms
from tests.mark_utils import arg_mark
from tests.device_utils import set_device
import torch_npu
import psutil
import time

kDeviceMem = "device_mem"
kHostMem = "host_mem"
kTime = "time"


def mark_ms_resource():
    device_mem = ms.runtime.memory_allocated()
    process = psutil.Process()
    memory_info = process.memory_info()
    host_mem = memory_info.rss
    return {kDeviceMem: device_mem, kHostMem: host_mem, kTime: time.time()}


def mark_torch_resource():
    device_mem = torch_npu.npu.memory_allocated()
    process = psutil.Process()
    memory_info = process.memory_info()
    host_mem = memory_info.rss
    return {kDeviceMem: device_mem, kHostMem: host_mem, kTime: time.time()}


def cost_resource(start_resource, end_resource):
    cost_device_mem = end_resource[kDeviceMem] - start_resource[kDeviceMem]
    cost_host_mem = end_resource[kHostMem] - start_resource[kHostMem]
    cost_time = end_resource[kTime] - start_resource[kTime]
    return {kDeviceMem: cost_device_mem, kHostMem: cost_host_mem, kTime: cost_time}


def runtime_current_stream_ms():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """

    # warm up
    for i in range(10):
        cur_stream = ms.runtime.current_stream()

    start_resource = mark_ms_resource()
    for i in range(1000):
        cur_stream = ms.runtime.current_stream()
    end_resource = mark_ms_resource()
    ms_cost = cost_resource(start_resource, end_resource)
    print("\n\nmindspore:", ms_cost, flush=True)

    # warn up
    for i in range(10):
        cur_stream = torch_npu.npu.current_stream()
    start_resource = mark_torch_resource()
    for i in range(1000):
        cur_stream = torch_npu.npu.current_stream()
    end_resource = mark_torch_resource()
    torch_cost = cost_resource(start_resource, end_resource)
    print("torch:", torch_cost, flush=True)


class TestStreamApi():
    def bind_to_cpu(self):
        p = psutil.Process()
        p.cpu_affinity([0])

    def setup_method(self):
        self.bind_to_cpu()
        set_device()
        context.set_context(mode=context.PYNATIVE_MODE)

    def ms_current_stream(self):
        cur_stream = ms.runtime.current_stream()

    def torch_current_stream(self):
        cur_stream = torch_npu.npu.current_stream()

    def framework(self, test_name, ms_func, torch_func):
        start_max_device_mem = ms.runtime.max_memory_allocated()
        ms_func()
        end_max_device_mem = ms.runtime.max_memory_allocated()
        ms_cost_device_mem = end_max_device_mem - start_max_device_mem

        start_time = time.time()
        for i in range(1000):
            ms_func()
        end_time = time.time()
        ms_cost_time = end_time - start_time

        start_max_device_mem = torch_npu.npu.max_memory_allocated()
        ms_func()
        end_max_device_mem = torch_npu.npu.max_memory_allocated()
        torch_cost_device_mem = end_max_device_mem - start_max_device_mem

        start_time = time.time()
        for i in range(1000):
            torch_func()
        end_time = time.time()
        torch_cost_time = end_time - start_time

        print("Test [{}] result:".format(test_name))
        print("[MS] max device memory: {}, cost time:{}".format(ms_cost_device_mem, ms_cost_time), flush=True)
        print("[Torch] max device memory: {}, cost time:{}".format(torch_cost_device_mem, torch_cost_time), flush=True)

    def test_current_stream(self):
        self.framework("current_stream", self.ms_current_stream, self.torch_current_stream)
