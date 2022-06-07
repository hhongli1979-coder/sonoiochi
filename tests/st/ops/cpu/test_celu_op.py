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
import pytest
import time
import numpy as np
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore import Tensor, context
from mindspore.ops.functional import vmap
from mindspore.ops import functional as F
from mindspore.common.api import ms_function, _pynative_executor

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class CeluTEST(nn.Cell):
    def __init__(self, alpha):
        super(CeluTEST, self).__init__()
        self.celu = P.CeLU(alpha)

    def construct(self, x):
        return self.celu(x)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
def test_celu_op(data_type):
    """
    Feature: Celu cpu kernel
    Description: test the celu alpha = 1.0.
    Expectation: match to np benchmark.
    """
    error = 1e-6
    if data_type == np.float16:
        error = 1e-3
    celu = CeluTEST(1.)
    x = Tensor(np.array([-2.0, -1.0, 1.0, 2.0]).astype(data_type))
    expect = np.array([-0.86468184, -0.6321212, 1., 2.]).astype(data_type)
    context.set_context(mode=context.GRAPH_MODE)
    output = celu(x)
    print(output)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=error)
    context.set_context(mode=context.PYNATIVE_MODE)
    output = celu(x)
    print(output)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=error)



@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
def test_celu_func(data_type):
    """
    Feature: Celu cpu kernel
    Description: test the celu alpha = 1.0.
    Expectation: match to np benchmark.
    """
    error = 1e-6
    if data_type == np.float16:
        error = 1e-3
    x = Tensor(np.array([-2.0, -1.0, 1.0, 2.0]).astype(data_type))
    expect = np.array([-0.86468184, -0.6321212, 1., 2.]).astype(data_type)
    context.set_context(mode=context.GRAPH_MODE)
    output = F.celu(x, 1.0)
    print(output)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=error)
    context.set_context(mode=context.PYNATIVE_MODE)
    output = F.celu(x, 1.0)
    print(output)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=error)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
def test_celu_tensor(data_type):
    """
    Feature: Celu cpu kernel
    Description: test the celu alpha = 1.0.
    Expectation: match to np benchmark.
    """
    error = 1e-6
    if data_type == np.float16:
        error = 1e-3
    x = Tensor(np.array([-2.0, -1.0, 1.0, 2.0]).astype(data_type))
    expect = np.array([-0.86468184, -0.6321212, 1., 2.]).astype(data_type)
    context.set_context(mode=context.GRAPH_MODE)
    output = x.celu(1.0)
    print(output)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=error)
    context.set_context(mode=context.PYNATIVE_MODE)
    output = x.celu(1.0)
    print(output)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=error)

def test_vmap():
    """
    Feature: Bitwise cpu kernel.
    Description: test the rightness of Bitwise vmap feature.
    Expectation: Success.
    """

    def cal_celu(x):
        return P.CeLU(1.0)(x)

    x = Tensor(np.array([[-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0],
               [-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0]]).astype(np.float32))
    expect = np.array([[-0.86468184, -0.6321212, 1., 2.], [-0.86468184, -0.6321212, 1., 2.], [-0.86468184, -0.6321212, 1., 2.], [-0.86468184, -0.6321212, 1., 2.],
                      [-0.86468184, -0.6321212, 1., 2.], [-0.86468184, -0.6321212, 1., 2.], [-0.86468184, -0.6321212, 1., 2.], [-0.86468184, -0.6321212, 1., 2.]]).astype(np.float32)

    xx = F.sub(x, 0)                     # 【注意】执行一条无关的计算，排除设配初始化时间的影响
    _pynative_executor.sync()

    vmap_celu = vmap(cal_celu, in_axes=(0), out_axes=0)

    # End to end vmap duration.
    start_time = time.perf_counter()
    output = vmap_celu(x)
    _pynative_executor.sync()           # 【注意】PyNative保证结果执行完再执行之后的语句
    end_time = time.perf_counter()
    vmap_e2e_dur = end_time - start_time
    # print(output)
    assert (output.asnumpy() == expect).all()

    # Pure vmap execute duration.
    start_time = time.perf_counter()
    output = vmap_celu(x)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    vmap_dur = end_time - start_time

    # Pure vmap average execute duration of 100 times.
    vmap_durs = []
    repeat_time = 100
    for i in range(repeat_time):
        start_time = time.perf_counter()
        output = vmap_celu(x)
        _pynative_executor.sync()
        if i > 0:
            end_time = time.perf_counter()
            vmap_durs.append(end_time - start_time)

    vmap_dur_avg = sum(vmap_durs)/len(vmap_durs)

    # 【注意】由于Vmap特性在PyNative模式下基于ms_function实现，统一基准，for循环实现也基于ms_function
    @ms_function
    def manually_batched(xs):
        output = []
        for i in range(xs.shape[0]):
            output.append(cal_celu(xs[i]))
        return F.stack(output)

    # End to end for-loop duration.
    start_time = time.perf_counter()
    _ = manually_batched(x)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    manual_e2e_dur = end_time - start_time

    # Pure for-loop execute duration.
    start_time = time.perf_counter()
    expect_m = manually_batched(x)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    manual_dur = end_time - start_time

    # Pure for-loop average execute duration of 100 times.
    manual_durs = []
    for i in range(repeat_time):
        start_time = time.perf_counter()
        expect = manually_batched(x)
        _pynative_executor.sync()
        if i > 0:
            end_time = time.perf_counter()
            manual_durs.append(end_time - start_time)

    manual_dur_avg = sum(manual_durs)/len(manual_durs)

    assert manual_dur >= vmap_dur

    assert (output.asnumpy() == expect_m.asnumpy()).all()

    # print(output)
    print(expect_m)
    print("Manual end to end perf: {}, execution perf: {}".format(
        manual_e2e_dur, manual_dur))
    print("Vmap end to end perf: {}, execution perf: {}".format(
        vmap_e2e_dur, vmap_dur))
