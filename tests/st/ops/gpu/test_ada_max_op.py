# Copyright 2020-2022 Huawei Technologies Co., Ltd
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

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor, Parameter
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

eps_f32 = np.array([1e-4 for i in range(9)]).reshape(3, 3)
eps_f16 = np.array([1e-3 for i in range(9)]).reshape(3, 3)

class Net(nn.Cell):
    def __init__(self, var_np, m_np, v_np):
        super(Net, self).__init__()
        self.apply_adamax = P.ApplyAdaMax()
        self.var = Parameter(Tensor(var_np), name="var")
        self.m = Parameter(Tensor(m_np), name="accum")
        self.v = Parameter(Tensor(v_np), name="accum_update")

    def construct(self, beta1_power, lr, beta1, beta2, epsilon, grad):
        z = self.apply_adamax(self.var, self.m, self.v, beta1_power, lr, beta1, beta2, epsilon, grad)
        return z

def main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np):
    beta1_power = Tensor(beta1_power_np)
    lr = Tensor(lr_np)
    beta1 = Tensor(beta1_np)
    beta2 = Tensor(beta2_np)
    epsilon = Tensor(epsilon_np)
    grad = Tensor(grident_np)

    expect_m = beta1_np * m_np + (1-beta1_np) * grident_np
    expect_v = np.maximum(abs(grident_np), beta2_np * v_np)
    expect_var = var_np - lr_np * expect_m / (1-beta1_power_np) / (expect_v + epsilon_np)

    net = Net(var_np,m_np,v_np)

    out = net(beta1_power, lr, beta1, beta2, epsilon, grad)
    res_var_mindspore = out[0].asnumpy()
    res_m_mindspore = out[1].asnumpy()
    res_v_mindspore = out[2].asnumpy()

    return expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_apply_adamax_fff():
    # numpy op

    var_np = np.random.rand(3, 3).astype(np.float32)
    m_np = np.random.rand(3, 3).astype(np.float32)
    v_np = np.random.rand(3, 3).astype(np.float32)

    beta1_power_np = np.array(0.001).astype(np.float32)
    lr_np = np.array(0.001).astype(np.float32)
    beta1_np = np.array(0.3).astype(np.float32)
    beta2_np = np.array(0.3).astype(np.float32)
    epsilon_np = np.array(1e-6).astype(np.float32)

    grident_np = np.random.rand(3, 3).astype(np.float32)

    expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore = \
        main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np)


    print(f'expect_m:{expect_m}, but got res_m:{res_m_mindspore}')
    print(f'expect_v:{expect_v}, but got res_v:{res_v_mindspore}')
    print(f'expect_var:{expect_var}, but got res_var:{res_var_mindspore}')

    print(f'got\n{abs(expect_m - res_m_mindspore)},'
          f'\n{abs(expect_v - res_v_mindspore)}'
          f'\n{abs(expect_var - res_var_mindspore)}')


    assert np.all(expect_m - res_m_mindspore < eps_f32)
    assert np.all(expect_v - res_v_mindspore < eps_f32)
    assert np.all(expect_var - res_var_mindspore < eps_f32)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_apply_adamax_ffh():
    # numpy op

    var_np = np.random.rand(3, 3).astype(np.float32)
    m_np = np.random.rand(3, 3).astype(np.float32)
    v_np = np.random.rand(3, 3).astype(np.float32)

    beta1_power_np = np.array(0.001).astype(np.float32)
    lr_np = np.array(0.001).astype(np.float32)
    beta1_np = np.array(0.3).astype(np.float32)
    beta2_np = np.array(0.3).astype(np.float32)
    epsilon_np = np.array(1e-6).astype(np.float32)

    grident_np = np.random.rand(3, 3).astype(np.float32)

    expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore = \
        main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np)


    print(f'expect_m:{expect_m}, but got res_m:{res_m_mindspore}')
    print(f'expect_v:{expect_v}, but got res_v:{res_v_mindspore}')
    print(f'expect_var:{expect_var}, but got res_var:{res_var_mindspore}')

    print(f'got\n{abs(expect_m - res_m_mindspore)},'
          f'\n{abs(expect_v - res_v_mindspore)}'
          f'\n{abs(expect_var - res_var_mindspore)}')


    assert np.all(expect_m - res_m_mindspore < eps_f16)
    assert np.all(expect_v - res_v_mindspore < eps_f16)
    assert np.all(expect_var - res_var_mindspore < eps_f16)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_apply_adamax_fhf():
    # numpy op

    var_np = np.random.rand(3, 3).astype(np.float32)
    m_np = np.random.rand(3, 3).astype(np.float32)
    v_np = np.random.rand(3, 3).astype(np.float32)

    beta1_power_np = np.array(0.001).astype(np.float16)
    lr_np = np.array(0.001).astype(np.float16)
    beta1_np = np.array(0.3).astype(np.float16)
    beta2_np = np.array(0.3).astype(np.float16)
    epsilon_np = np.array(1e-6).astype(np.float16)

    grident_np = np.random.rand(3, 3).astype(np.float32)

    expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore = \
        main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np)


    print(f'expect_m:{expect_m}, but got res_m:{res_m_mindspore}')
    print(f'expect_v:{expect_v}, but got res_v:{res_v_mindspore}')
    print(f'expect_var:{expect_var}, but got res_var:{res_var_mindspore}')

    print(f'got\n{abs(expect_m - res_m_mindspore)},'
          f'\n{abs(expect_v - res_v_mindspore)}'
          f'\n{abs(expect_var - res_var_mindspore)}')


    assert np.all(expect_m - res_m_mindspore < eps_f16)
    assert np.all(expect_v - res_v_mindspore < eps_f16)
    assert np.all(expect_var - res_var_mindspore < eps_f16)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_apply_adamax_fhh():
    # numpy op

    var_np = np.random.rand(3, 3).astype(np.float32)
    m_np = np.random.rand(3, 3).astype(np.float32)
    v_np = np.random.rand(3, 3).astype(np.float32)

    beta1_power_np = np.array(0.001).astype(np.float16)
    lr_np = np.array(0.001).astype(np.float16)
    beta1_np = np.array(0.3).astype(np.float16)
    beta2_np = np.array(0.3).astype(np.float16)
    epsilon_np = np.array(1e-6).astype(np.float16)

    grident_np = np.random.rand(3, 3).astype(np.float16)

    expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore = \
        main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np)


    print(f'expect_m:{expect_m}, but got res_m:{res_m_mindspore}')
    print(f'expect_v:{expect_v}, but got res_v:{res_v_mindspore}')
    print(f'expect_var:{expect_var}, but got res_var:{res_var_mindspore}')

    print(f'got\n{abs(expect_m - res_m_mindspore)},'
          f'\n{abs(expect_v - res_v_mindspore)}'
          f'\n{abs(expect_var - res_var_mindspore)}')


    assert np.all(expect_m - res_m_mindspore < eps_f16)
    assert np.all(expect_v - res_v_mindspore < eps_f16)
    assert np.all(expect_var - res_var_mindspore < eps_f16)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_apply_adamax_hfh():
    # numpy op

    var_np = np.random.rand(3, 3).astype(np.float16)
    m_np = np.random.rand(3, 3).astype(np.float16)
    v_np = np.random.rand(3, 3).astype(np.float16)

    beta1_power_np = np.array(0.001).astype(np.float32)
    lr_np = np.array(0.001).astype(np.float32)
    beta1_np = np.array(0.3).astype(np.float32)
    beta2_np = np.array(0.3).astype(np.float32)
    epsilon_np = np.array(1e-6).astype(np.float32)

    grident_np = np.random.rand(3, 3).astype(np.float16)

    expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore = \
        main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np)


    print(f'expect_m:{expect_m}, but got res_m:{res_m_mindspore}')
    print(f'expect_v:{expect_v}, but got res_v:{res_v_mindspore}')
    print(f'expect_var:{expect_var}, but got res_var:{res_var_mindspore}')

    print(f'got\n{abs(expect_m - res_m_mindspore)},'
          f'\n{abs(expect_v - res_v_mindspore)}'
          f'\n{abs(expect_var - res_var_mindspore)}')


    assert np.all(expect_m - res_m_mindspore < eps_f16)
    assert np.all(expect_v - res_v_mindspore < eps_f16)
    assert np.all(expect_var - res_var_mindspore < eps_f16)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_apply_adamax_hhh():
    # numpy op

    var_np = np.random.rand(3, 3).astype(np.float16)
    m_np = np.random.rand(3, 3).astype(np.float16)
    v_np = np.random.rand(3, 3).astype(np.float16)

    beta1_power_np = np.array(0.001).astype(np.float16)
    lr_np = np.array(0.001).astype(np.float16)
    beta1_np = np.array(0.3).astype(np.float16)
    beta2_np = np.array(0.3).astype(np.float16)
    epsilon_np = np.array(1e-6).astype(np.float16)

    grident_np = np.random.rand(3, 3).astype(np.float16)

    expect_m, expect_v, expect_var, res_m_mindspore, res_v_mindspore, res_var_mindspore = \
        main_test(var_np,m_np,v_np,beta1_power_np, lr_np, beta1_np, beta2_np, epsilon_np, grident_np)


    print(f'expect_m:{expect_m}, but got res_m:{res_m_mindspore}')
    print(f'expect_v:{expect_v}, but got res_v:{res_v_mindspore}')
    print(f'expect_var:{expect_var}, but got res_var:{res_var_mindspore}')

    print(f'got\n{abs(expect_m - res_m_mindspore)},'
          f'\n{abs(expect_v - res_v_mindspore)}'
          f'\n{abs(expect_var - res_var_mindspore)}')


    assert np.all(expect_m - res_m_mindspore < eps_f16)
    assert np.all(expect_v - res_v_mindspore < eps_f16)
    assert np.all(expect_var - res_var_mindspore < eps_f16)

