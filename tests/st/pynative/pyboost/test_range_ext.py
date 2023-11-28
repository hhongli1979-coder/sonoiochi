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
import pytest
import numpy as np
import mindspore
from mindspore import Tensor, context
from mindspore.ops.auto_generate.gen_pyboost_func import range_ext

def range_ext_forward_func(start, end, step, dtype):
    return range_ext(start, end, step, dtype)

def range_ext_backward_func(start, end, step, dtype):
    return ops.grad(range_ext_forward_func, (0))(start, end, step, dtype)

start_stop_step_ = [
    (1.1, 10.1, np.random.rand()+1),
    (1, 10, 2),
    (1.00, 10.000, 2.000),
    (10, -11, np.random.rand()-2),
    (-10, 11, 1.5),
    (np.random.randint(1, 10), np.random.randint(11, 100), np.random.rand()+5),
    (np.random.randint(11, 100), np.random.randint(-10, -1), np.random.rand()-5),
]

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize("start_stop_step", start_stop_step_)
def test_range_ext_ascend(start_stop_step):
    """
    Feature: test range_ext operator
    Description: test range_ext run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend", mode=mode)
    start, stop, step = start_stop_step
    output = range_ext(start, stop, step)
    expect = np.arange(start, stop, step)
    print("output: ", output)
    print("expect", expect)
    assert np.allclose(output.asnumpy(), expect)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.env_onecard
def test_range_ext_backward_ascend(start_stop_step):
    """
    Feature: test range_ext operator
    Description: test range_ext run by pyboost
    Expectation: success
    """
    context.set_context(device_target="Ascend", mode=mode)
    start, stop, step = 1, 10, 2
    dtype = ms.float32
    output = range_backward_func(start, stop, step, dtype)
    expect = 0
    print("output: ", output)
    print("expect", expect)
    assert np.allclose(output.asnumpy(), expect)
