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
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.nn as nn
import mindspore.context as context

from mindspore.ops.functional import vmap
from mindspore.ops import functional as F
from mindspore.common.api import ms_function, _pynative_executor


context.set_context(mode=context.GRAPH_MODE, device_target='CPU')

class CdistTEST(nn.Cell):
    def __init__(self, p):
        super(CdistTEST, self).__init__()
        self.cdist = P.Cdist(p)

    def construct(self, x1, x2):
        return self.cdist(x1, x2)

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistP2_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = 2.0.
    Expectation: the output[0] is same as numpy
    """
    cdist = CdistTEST(2.)
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist(x1, x2)
    expect = np.array([[[2.828427, 2.828427], [1.4142135, 1.4142135]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistP0_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = 0.0.
    Expectation: the output[0] is same as numpy
    """
    cdist = CdistTEST(0.)
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist(x1, x2)
    expect = np.array([[[2.0, 2.0], [2.0, 2.0]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistP1_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = 1.0.
    Expectation: the output[0] is same as numpy
    """
    cdist = CdistTEST(1.)
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist(x1, x2)
    expect = np.array([[[4.0, 4.0], [2.0, 2.0]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistP8_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = 8.0.
    Expectation: the output[0] is same as numpy
    """
    cdist = CdistTEST(8.)
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist(x1, x2)
    expect = np.array([[[2.1810155, 2.1810155], [1.0905077, 1.0905077]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistPinf_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = inf.
    Expectation: the output[0] is same as numpy
    """
    cdist = CdistTEST(float('inf'))
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    output = cdist(x1, x2)
    expect = np.array([[[2., 2.], [1., 1.]]]).astype(np.float32)
    print(output)
    assert (output.asnumpy() == expect).all()



@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistP2_tensor_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = 2.0.
    Expectation: the output[0] is same as numpy
    """
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    expect = np.array([[[2.828427, 2.828427], [1.4142135, 1.4142135]]]).astype(np.float32)
    output = x1.cdist(x2, 2.0)
    assert (output.asnumpy() == expect).all()
    print(output)



@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_CdistP2_func_float32():
    """
    Feature: Cdist cpu kernel
    Description: test the cdist p = 2.0.
    Expectation: the output[0] is same as numpy
    """
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))
    expect = np.array([[[2.828427, 2.828427], [1.4142135, 1.4142135]]]).astype(np.float32)
    output = F.cdist(x1, x2, 2.0)
    assert (output.asnumpy() == expect).all()
    print(output)


def test_vmap():
    """
    Feature: Bitwise cpu kernel.
    Description: test the rightness of Bitwise vmap feature.
    Expectation: Success.
    """

    def cal_cdist(x, y):
        return P.Cdist(2.0)(x, y)
  
    x1 = Tensor(np.array([[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]],[[1.0, 1.0], [2.0, 2.0]]]).astype(np.float32))
    x2 = Tensor(np.array([[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]],[[3.0, 3.0], [3.0, 3.0]]]).astype(np.float32))

    expect = np.array([[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]],[[2.828427, 2.828427], [1.4142135, 1.4142135]]]).astype(np.float32)
 

    x = F.sub(x1, 0)                     # 【注意】执行一条无关的计算，排除设配初始化时间的影响
    _pynative_executor.sync()

    vmap_cdist = vmap(cal_cdist, in_axes=(0), out_axes=0)

    # End to end vmap duration.
    start_time = time.perf_counter()
    output = vmap_cdist(x1, x2)
    _pynative_executor.sync()           # 【注意】PyNative保证结果执行完再执行之后的语句
    end_time = time.perf_counter()
    vmap_e2e_dur = end_time - start_time
    # print(output)
    assert (output.asnumpy() == expect).all()

    # Pure vmap execute duration.
    start_time = time.perf_counter()
    output = vmap_cdist(x1, x2)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    vmap_dur = end_time - start_time
  
    # Pure vmap average execute duration of 100 times.
    vmap_durs = []
    repeat_time = 100
    for i in range(repeat_time):
        start_time = time.perf_counter()
        output = vmap_cdist(x1, x2)
        _pynative_executor.sync()
        if i > 0:
            end_time = time.perf_counter()
            vmap_durs.append(end_time - start_time)
    
    vmap_dur_avg = sum(vmap_durs)/len(vmap_durs)

    @ms_function                       # 【注意】由于Vmap特性在PyNative模式下基于ms_function实现，统一基准，for循环实现也基于ms_function
    def manually_batched(xs, ys):
        output = []
        for i in range(xs.shape[0]):
            output.append(cal_cdist(xs[i], ys[i]))
        return F.stack(output)


    # End to end for-loop duration.
    start_time = time.perf_counter()
    _ = manually_batched(x1, x2)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    manual_e2e_dur = end_time - start_time

    # Pure for-loop execute duration.
    start_time = time.perf_counter()
    expect_m = manually_batched(x1, x2)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    manual_dur = end_time - start_time

    # Pure for-loop average execute duration of 100 times.
    manual_durs = []
    for i in range(repeat_time):
        start_time = time.perf_counter()
        expect = manually_batched(x1, x2)
        _pynative_executor.sync()
        if i > 0:
            end_time = time.perf_counter()
            manual_durs.append(end_time - start_time)
    
    manual_dur_avg = sum(manual_durs)/len(manual_durs)

    assert manual_dur >= vmap_dur

    assert (output.asnumpy() == expect_m.asnumpy()).all()

    # print(output)
    print(expect_m)
    print("Manual end to end perf: {}, execution perf: {}".format(manual_e2e_dur, manual_dur))
    print("Vmap end to end perf: {}, execution perf: {}".format(vmap_e2e_dur, vmap_dur))


