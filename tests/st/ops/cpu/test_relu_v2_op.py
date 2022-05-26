# Copyright 2022 Huawei Technologies Co., Ltd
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

import time
import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common.parameter import Parameter
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.functional import vmap
from mindspore.common.api import ms_function

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.int32])
def test_relu_v2(dtype):
    """
    Feature: ReLUV2 cpu kernel
    Description: test the rightness of ReLUV2 cpu kernel, note: the mask output is useless.
    Expectation: the output[0] is same as numpy
    """
    class Net4DReLUV2(nn.Cell):
        def __init__(self):
            super(Net4DReLUV2, self).__init__()
            self.reluv2 = P.ReLUV2()
            self.x = Parameter(Tensor(np.array([[[[-1, 1, 10],
                                                  [1, -1, 1],
                                                  [10, 1, -1]]]], dtype=dtype)), name='x')

        def construct(self):
            return self.reluv2(self.x)

    reluv2 = Net4DReLUV2()
    output, _ = reluv2()
    expect = np.array([[[[0, 1, 10],
                         [1, 0, 1],
                         [10, 1, 0]]]], dtype=dtype)
    assert np.allclose(output.asnumpy(), expect)


def np_all_close_with_loss(out, expect):
    """np_all_close_with_loss"""
    return np.allclose(out, expect, 0.0005, 0.0005, equal_nan=True)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [np.float32, np.float16])
def test_relu_v2_vmap(dtype):
    """
    Feature: ReLUV2 cpu kernel
    Description: test the rightness of ReLUV2 cpu kernel vmap feature.
    Expectation: Success.
    """

    def fast_reluv2_func(x):
        return P.ReLUV2()(x)

    # @ms_function
    # def manually_batched(x1s):
    #     """manually_batched"""
    #     output = []
    #     for i in range(x1s.shape[0]):
    #         out, _ = fast_reluv2_func(x1s[i])
    #         output.append(out)
    #     return F.stack(output)

    vmap_once = vmap(fast_reluv2_func, in_axes=(0), out_axes=(0))


    @ms_function
    def one_vmap(x1s):
        output = []
        for i in range(x1s.shape[0]):
            out, _ = vmap_once(x1s[i])
            output.append(out)
        return F.stack(output)

    x1shape = (20, 10, 10, 10, 10, 10)
    np.random.seed(2)
    prop = 100 if np.random.random() > 0.5 else -100
    x1_np = (np.random.randn(*x1shape) * prop).astype(dtype)
    x1 = Tensor(x1_np)

    start_time = time.perf_counter()
    vmap_twice_output, _ = vmap(vmap(fast_reluv2_func,
                                     in_axes=(0), out_axes=(0)), in_axes=(0), out_axes=(0))(x1)
    vmap_time = time.perf_counter() - start_time

    start_time_manually = time.perf_counter()
    output_manually = fast_reluv2_func(x1)
    manually_time = time.perf_counter() - start_time_manually

    vmap_once_output = one_vmap(x1)

    assert np_all_close_with_loss(
        vmap_twice_output.asnumpy(), output_manually.asnumpy())
    assert np_all_close_with_loss(
        vmap_once_output.asnumpy(), output_manually.asnumpy())
    print("vmap_time", vmap_time)
    print("manually_time", manually_time)
    # assert vmap_time < manually_time
