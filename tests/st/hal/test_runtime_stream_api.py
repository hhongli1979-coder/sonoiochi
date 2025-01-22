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


def bind_to_cpu():
    p = psutil.Process()
    p.cpu_affinity([0, 1])


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_current_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """

    bind_to_cpu()
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    # warm up
    for i in range(10):
        cur_stream = ms.runtime.current_stream()

    start_resource = mark_ms_resource()
    for i in range(1000):
        cur_stream = ms.runtime.current_stream()
    end_resource = mark_ms_resource()
    ms_cost = cost_resource(start_resource, end_resource)
    print("mindspore:", ms_cost)

    # warn up
    for i in range(10):
        cur_stream = torch_npu.npu.current_stream()
    start_resource = mark_torch_resource()
    for i in range(1000):
        cur_stream = torch_npu.npu.current_stream()
    end_resource = mark_torch_resource()
    torch_cost = cost_resource(start_resource, end_resource)
    print("torch:", torch_cost)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_default_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    default_stream = ms.runtime.default_stream()

    default_stream = torch_npu.npu.default_stream()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_comm_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    default_stream = ms.runtime.communication_stream()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_sync():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    ms.runtime.synchronize()

    torch_npu.npu.synchronize()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.Stream api.
    Expectation: runtime.Stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()

    s1 = torch_npu.npu.Stream()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_sync_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.Stream api.
    Expectation: runtime.Stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()
    s1.synchronize()

    s1 = torch_npu.npu.Stream()
    s1.synchronize()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_set_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()
    ms.runtime.set_cur_stream(s1)

    s1 = torch_npu.npu.Stream()
    torch_npu.npu.set_stream(s1)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_runtime_stream_query():
    """
    Feature: runtime stream api.
    Description: Test runtime.Stream.query api.
    Expectation: runtime.Stream.query api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()
    s1.query()

    s1 = torch_npu.npu.Stream()
    s1.query()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_runtime_wait_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.Stream.wait_stream api.
    Expectation: runtime.Stream.wait_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()
    s2 = ms.runtime.Stream()
    with ms.runtime.StreamCtx(s2):
        s2.wait_stream(s1)

    s1 = torch_npu.npu.Stream()
    s2 = torch_npu.npu.Stream()
    with torch_npu.npu.stream(s2):
        s2.wait_stream(s2)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_runtime_stream_ctx():
    """
    Feature: runtime stream api.
    Description: Test runtime.Stream.wait_stream api.
    Expectation: runtime.Stream.wait_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()
    with ms.runtime.StreamCtx(s1):
        pass

    s1 = torch_npu.npu.Stream()
    with torch_npu.npu.stream(s1):
        pass


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_stream_record_event():
    """
    Feature: runtime stream api.
    Description: Test runtime.cur_stream api.
    Expectation: runtime.cur_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.current_stream()
    s1.record_event()

    s1 = torch_npu.npu.current_stream()
    s1.record_event()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_stream_wait_event():
    """
    Feature: runtime stream api.
    Description: Test runtime.Stream.wait_event api.
    Expectation: runtime.Stream.wait_event api performs as expected.
    """

    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    cur_stream = ms.runtime.current_stream()
    s1 = ms.runtime.Stream()
    ev = ms.runtime.Event()

    with ms.runtime.StreamCtx(cur_stream):
        ev.record(cur_stream)

    with ms.runtime.StreamCtx(s1):
        s1.wait_event(ev)

    cur_stream = torch_npu.npu.current_stream()
    s1 = torch_npu.npu.Stream()
    ev = torch_npu.npu.Event()

    with torch_npu.npu.stream(cur_stream):
        ev.record(cur_stream)

    with torch_npu.npu.stream(s1):
        s1.wait_event(ev)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_hal_event_args():
    """
    Feature: runtime event api.
    Description: Test runtime.event args.
    Expectation: runtime.event performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)
    ev1 = ms.runtime.Event()
    ev2 = ms.runtime.Event(enable_timing=True, blocking=True)

    ev1 = torch_npu.npu.Event()
    ev2 = torch_npu.npu.Event(enable_timing=True, blocking=True)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_hal_event_record():
    """
    Feature: runtime event api.
    Description: Test runtime.event args.
    Expectation: runtime.event performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)
    ev1 = ms.runtime.Event()
    ev1.record()

    ev1 = torch_npu.npu.Event()
    ev1.record()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_hal_event_sync():
    """
    Feature: runtime event api.
    Description: Test runtime.event args.
    Expectation: runtime.event performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    def func(ev1, ev2):
        ev1.record()
        ev2.record()
        ev1.synchronize()
        ev2.synchronize()

    ev1 = ms.runtime.Event()
    ev2 = ms.runtime.Event(enable_timing=True, blocking=True)
    func(ev1, ev2)

    ev1 = torch_npu.npu.Event()
    ev2 = torch_npu.npu.Event(enable_timing=True, blocking=True)
    func(ev1, ev2)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_hal_event_query():
    """
    Feature: runtime event api.
    Description: Test runtime.event args.
    Expectation: runtime.event performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)
    ev1 = ms.runtime.Event()
    ev1.record()
    ev1.query()

    ev1 = torch_npu.npu.Event()
    ev1.record()
    ev1.query()


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_hal_event_elapsed_time():
    """
    Feature: runtime event api.
    Description: Test runtime.event.elapsed_time.
    Expectation: runtime.event.elapsed_time performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    start = ms.runtime.Event(enable_timing=True)
    end = ms.runtime.Event(enable_timing=True)
    start.record()
    end.record()
    start.synchronize()
    end.synchronize()
    elapsed_time = start.elapsed_time(end)

    start = torch_npu.npu.Event(enable_timing=True)
    end = torch_npu.npu.Event(enable_timing=True)
    start.record()
    end.record()
    start.synchronize()
    end.synchronize()
    elapsed_time = start.elapsed_time(end)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_hal_event_wait():
    """
    Feature: runtime event api.
    Description: Test runtime.event.wait.
    Expectation: runtime.device.wait as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    s1 = ms.runtime.Stream()
    ev1 = ms.runtime.Event()
    ev1.record()

    with ms.runtime.StreamCtx(s1):
        ev1.wait()

    s1 = torch_npu.npu.Stream()
    ev1 = torch_npu.npu.Event()
    ev1.record()

    with torch_npu.npu.stream(s1):
        ev1.wait()
