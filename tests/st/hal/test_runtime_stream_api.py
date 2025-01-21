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
from mindspore import Tensor, ops, grad, jit
import mindspore as ms
import numpy as np
from tests.mark_utils import arg_mark
from tests.device_utils import set_device
import torch_npu


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_runtime_current_stream():
    """
    Feature: runtime stream api.
    Description: Test runtime.set_cur_stream api.
    Expectation: runtime.set_cur_stream api performs as expected.
    """
    set_device()
    context.set_context(mode=context.PYNATIVE_MODE)

    cur_stream = ms.runtime.current_stream()

    cur_stream = torch_npu.npu.current_stream()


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




