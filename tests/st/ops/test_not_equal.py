# Copyright 2024 Huawei Technologies Co., Ltd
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

import os
import pytest
import numpy as np
import random
from mindspore import context, nn, Tensor, ops
from mindspore import Profiler


def random_int_list(start, stop, length):
    """
    Feature: random_int_list
    Description: random_int_list
    Expectation: start <= out <= stop
    """
    random_list = []
    for i in range(length):
        random_list.append(random.randint(start, stop))
    return random_list


class NotEqualNet(nn.Cell):
    def construct(self, x, y):
        return x != y


def not_equal_net(x_shape, y_shape, dtype):
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

    x = np.random.randn(*x_shape).astype(dtype)
    y = np.random.randn(*y_shape).astype(dtype)

    net = NotEqualNet()

    output = net(Tensor(x), Tensor(y))
    expect = x != y

    np.testing.assert_array_almost_equal(output.asnumpy(), expect)

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize("data_type", [np.float16, np.float32])
def test_not_equal_sameshape(data_type):
    """
    Feature: test not_equal operator in graph mode.
    Description: test not_equal.
    Expectation: the result is correct
    """

    # profiler = Profiler(start_profile=False, output_path=f"profile")
    # profiler.start()

    x_shape = (1,)
    y_shape = (1,)
    not_equal_net(x_shape, y_shape, data_type)

    x_shape = (4096,)
    y_shape = (4096,)
    not_equal_net(x_shape, y_shape, data_type)
    
    x_shape = (256, 64)
    y_shape = (256, 64)
    not_equal_net(x_shape, y_shape, data_type)

    # profiler.stop()
    # profiler.analyse()

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.parametrize("data_type", [np.int32])
def test_not_equal_sameshape_int32(data_type):
    """
    Feature: test not_equal operator in graph mode.
    Description: test not_equal.
    Expectation: the result is correct
    """

    # profiler = Profiler(start_profile=False, output_path=f"profile")
    # profiler.start()

    x_shape = (1,)
    y_shape = (1,)
    not_equal_net(x_shape, y_shape, data_type)

    x_shape = (4096,)
    y_shape = (4096,)
    not_equal_net(x_shape, y_shape, data_type)
    
    x_shape = (256, 64)
    y_shape = (256, 64)
    not_equal_net(x_shape, y_shape, data_type)

    # profiler.stop()
    # profiler.analyse()

@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.platform_ascend310p
@pytest.mark.parametrize("data_type", [np.int32, np.float16, np.float32]) 
def test_not_equal_scalar(data_type):
    """
    Feature: test not_equal operator in graph mode.
    Description: test not_equal.
    Expectation: the result is correct
    """
    x_shape = (1,)
    y_shape = (8,)
    not_equal_net(x_shape, y_shape, data_type)
    
    x_shape = (1, 1)
    y_shape = (1024, 258)
    not_equal_net(x_shape, y_shape, data_type)

    x_shape = (1024, 258)
    y_shape = (1,)
    not_equal_net(x_shape, y_shape, data_type)

    x_shape = (1024, 1, 258)
    y_shape = (1, 1,)
    not_equal_net(x_shape, y_shape, data_type)
