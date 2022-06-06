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
import numpy as np
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore import Tensor, context, Parameter

import time
from mindspore.ops.functional import vmap
from mindspore.ops import functional as F
from mindspore.common.api import ms_function, _pynative_executor

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')


class ApplyProximalAdagradTEST(nn.Cell):
    def __init__(self):
        super(ApplyProximalAdagradTEST, self).__init__()
        self.apply_proximal_adagrad = P.ApplyProximalAdagrad()
        self.var = Parameter(
            Tensor(np.array([[0.6, 0.4], [0.1, 0.5]]).astype(np.float32)), name="var")
        self.accum = Parameter(
            Tensor(np.array([[0.6, 0.5], [0.2, 0.6]]).astype(np.float32)), name="accum")

    def construct(self, lr, l1, l2, grad):
        return self.apply_proximal_adagrad(self.var, self.accum, lr, l1, l2, grad)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize("data_type", [np.float32, np.float16])
def test_apply_proximal_adagrad_op(data_type):
    """
    Feature: ApplyProximalAdagrad cpu kernel
    Description: test the ApplyProximalAdagrad.
    Expectation: match to np benchmark.
    """
    adgrad = ApplyProximalAdagradTEST()
    error = 1e-6
    if data_type == np.float16:
        error = 1e-3

    lr = 0.01
    l1 = 0.0
    l2 = 0.0
    grad = Tensor(np.array([[0.3, 0.7], [0.1, 0.8]]).astype(np.float32))

    context.set_context(mode=context.GRAPH_MODE)
    output = adgrad(lr, l1, l2, grad)
    mindspore_var_out = output[0].asnumpy()
    mindspore_accum_out = output[1].asnumpy()
    print(mindspore_var_out)
    print(mindspore_accum_out)

    expect_var = np.array([[5.96388459e-01, 3.92964751e-01],
                          [9.78178233e-02, 4.92815793e-01]]).astype(data_type)
    expect_accum = np.array([[6.90000057e-01, 9.90000010e-01],
                            [2.10000008e-01, 1.24000001e+00]]).astype(data_type)

    np.testing.assert_allclose(mindspore_var_out, expect_var, rtol=error)
    np.testing.assert_allclose(mindspore_accum_out, expect_accum, rtol=error)


class AdgradNetVmap(nn.Cell):
    def __init__(self, net):
        super(AdgradNetVmap, self).__init__()
        self.net = net
        self.var = Parameter(
            Tensor(np.array([[[0.6, 0.4], [0.1, 0.5]], [[0.6, 0.4], [0.1, 0.5]]]).astype(np.float32)), name="var")
        self.accum = Parameter(
            Tensor(np.array([[[0.6, 0.5], [0.2, 0.6]], [[0.6, 0.5], [0.2, 0.6]]]).astype(np.float32)), name="accum")
        self.vmap_adagrad = vmap(self.net, in_axes=(
            0, 0, 0, None, None, 0), out_axes=0)

    def construct(self, lr, l1, l2, grad):
        return self.vmap_adagrad(self.var, self.accum, lr, l1, l2, grad)


def test_apply_proximal_adagrad_op_vmap():
    def cal_adagrad(var, accum, lr, l1, l2, grad):
        return P.ApplyProximalAdagrad()(var, accum, lr, l1, l2, grad)
    error = 1e-3
    grad = Tensor(np.array([[[0.3, 0.7], [0.1, 0.8]], [
                  [0.3, 0.7], [0.1, 0.8]]]).astype(np.float32))

    lr = Tensor(np.array([0.01, 0.01]).astype(np.float32))
    l1 = 0.
    l2 = Tensor(0.0)

    vmap_agrad = AdgradNetVmap(cal_adagrad)
    output = vmap_agrad(lr, l1, l2, grad)
    mindspore_var_out = output[0].asnumpy()
    mindspore_accum_out = output[1].asnumpy()
    print(mindspore_var_out)
    print(mindspore_accum_out)

    expect_var = np.array([[[5.96388459e-01, 3.92964751e-01],
                          [9.78178233e-02, 4.92815793e-01]], [[5.96388459e-01, 3.92964751e-01],
                                                              [9.78178233e-02, 4.92815793e-01]]]).astype(np.float32)
    expect_accum = np.array([[[6.90000057e-01, 9.90000010e-01],
                            [2.10000008e-01, 1.24000001e+00]], [[6.90000057e-01, 9.90000010e-01],
                                                                [2.10000008e-01, 1.24000001e+00]]]).astype(np.float32)

    np.testing.assert_allclose(mindspore_var_out, expect_var, rtol=error)
    np.testing.assert_allclose(mindspore_accum_out, expect_accum, rtol=error)


class AdgradNetVmap2(nn.Cell):
    def __init__(self, net):
        super(AdgradNetVmap2, self).__init__()
        self.net = net
        self.var = Parameter(
            Tensor(np.array([[[[0.6, 0.4], [0.1, 0.5]], [[0.6, 0.4], [0.1, 0.5]]], [[[0.6, 0.4], [0.1, 0.5]], [[0.6, 0.4], [0.1, 0.5]]]]).astype(np.float32)), name="var")
        self.accum = Parameter(
            Tensor(np.array([[[[0.6, 0.5], [0.2, 0.6]], [[0.6, 0.5], [0.2, 0.6]]], [[[0.6, 0.5], [0.2, 0.6]], [[0.6, 0.5], [0.2, 0.6]]]]).astype(np.float32)), name="accum")
        self.vmap_adagrad = vmap(vmap(self.net, in_axes=(
            0, 0, 0, 0, None, 0), out_axes=0), in_axes=(0, 0, 0, None, None, 0), out_axes=0)

    def construct(self, lr, l1, l2, grad):
        return self.vmap_adagrad(self.var, self.accum, lr, l1, l2, grad)


def test_apply_proximal_adagrad_op_vmap2():
    def cal_adagrad(var, accum, lr, l1, l2, grad):
        return P.ApplyProximalAdagrad()(var, accum, lr, l1, l2, grad)
    error = 1e-3
    grad = Tensor(np.array([[[[0.3, 0.7], [0.1, 0.8]], [[0.3, 0.7], [0.1, 0.8]]], [
                  [[0.3, 0.7], [0.1, 0.8]], [[0.3, 0.7], [0.1, 0.8]]]]).astype(np.float32))

    lr = Tensor(np.array([[0.01, 0.01], [0.01, 0.01]]).astype(np.float32))
    l1 = Tensor(np.array([0.0, 0.0]).astype(np.float32))
    l2 = Tensor(0.0)

    vmap_agrad = AdgradNetVmap2(cal_adagrad)

    output = vmap_agrad(lr, l1, l2, grad)

    mindspore_var_out = output[0].asnumpy()
    mindspore_accum_out = output[1].asnumpy()
    print(mindspore_var_out)
    print(mindspore_accum_out)

    expect_var = np.array([[[[5.96388459e-01, 3.92964751e-01],
                          [9.78178233e-02, 4.92815793e-01]], [[5.96388459e-01, 3.92964751e-01],
                                                              [9.78178233e-02, 4.92815793e-01]]],
        [[[5.96388459e-01, 3.92964751e-01],
          [9.78178233e-02, 4.92815793e-01]], [[5.96388459e-01, 3.92964751e-01],
                                              [9.78178233e-02, 4.92815793e-01]]]]).astype(np.float32)
    expect_accum = np.array([[[[6.90000057e-01, 9.90000010e-01],
                            [2.10000008e-01, 1.24000001e+00]], [[6.90000057e-01, 9.90000010e-01],
                                                                [2.10000008e-01, 1.24000001e+00]]], [[[6.90000057e-01, 9.90000010e-01],
                                                                                                      [2.10000008e-01, 1.24000001e+00]], [[6.90000057e-01, 9.90000010e-01],
                                                                                                                                          [2.10000008e-01, 1.24000001e+00]]]]).astype(np.float32)

    np.testing.assert_allclose(mindspore_var_out, expect_var, rtol=error)
    np.testing.assert_allclose(mindspore_accum_out, expect_accum, rtol=error)
	
	
	
# def test_vmap():
#     """
#     Feature: Bitwise cpu kernel.
#     Description: test the rightness of Bitwise vmap feature.
#     Expectation: Success.
#     """

#     def cal_gatherd(x, dim, index):
#         return P.GatherD()(x, dim, index)

#     x = Tensor(np.array([[[1, 2], [3, 4]], [[1, 2], [3, 4]], [
#                [1, 2], [3, 4]]]).astype(np.int32))
#     y = Tensor(np.array([[[0, 0], [1, 0]], [[0, 0], [1, 0]], [
#                [0, 0], [1, 0]]]).astype(np.int32))
#     gather_dim = 1

#     x = F.sub(x, 0)                     # 【注意】执行一条无关的计算，排除设配初始化时间的影响
#     _pynative_executor.sync()

#     vmap_gatherd = vmap(cal_gatherd, in_axes=(0, None, 0), out_axes=0)

#     # End to end vmap duration.
#     start_time = time.perf_counter()
#     _ = vmap_gatherd(x, gather_dim,  y)
#     _pynative_executor.sync()           # 【注意】PyNative保证结果执行完再执行之后的语句
#     end_time = time.perf_counter()
#     vmap_e2e_dur = end_time - start_time

#     # Pure vmap execute duration.
#     start_time = time.perf_counter()
#     outputs = vmap_gatherd(x, gather_dim,  y)
#     _pynative_executor.sync()
#     end_time = time.perf_counter()
#     vmap_dur = end_time - start_time

#     # Pure vmap average execute duration of 100 times.
#     # vmap_durs = []
#     # repeat_time = 100
#     # for i in range(repeat_time):
#     #     start_time = time.perf_counter()
#     #     outputs = vmap_gatherd(x, gather_dim,  y)
#     #     _pynative_executor.sync()
#     #     if i > 0:
#     #         end_time = time.perf_counter()
#     #          vmap_durs.append(end_time - start_time)
#     #
#     # vmap_dur_avg = sum(vmap_durs)/len(vmap_durs)

#     # 【注意】由于Vmap特性在PyNative模式下基于ms_function实现，统一基准，for循环实现也基于ms_function
#     @ms_function
#     def manually_batched(xs, dim, ws):
#         output = []
#         for i in range(xs.shape[0]):
#             output.append(cal_gatherd(xs[i], dim, ws[i]))
#         return F.stack(output)

#     # End to end for-loop duration.
#     start_time = time.perf_counter()
#     _ = manually_batched(x, gather_dim, y)
#     _pynative_executor.sync()
#     end_time = time.perf_counter()
#     manual_e2e_dur = end_time - start_time

#     # Pure for-loop execute duration.
#     start_time = time.perf_counter()
#     expect = manually_batched(x, gather_dim, y)
#     _pynative_executor.sync()
#     end_time = time.perf_counter()
#     manual_dur = end_time - start_time

#     # Pure for-loop average execute duration of 100 times.
#     # manual_durs = []
#     # for i in range(repeat_time):
#     #     start_time = time.perf_counter()
#     #     expect = manually_batched(x, gather_dim, y)
#     #     _pynative_executor.sync()
#     #     if i > 0:
#     #         end_time = time.perf_counter()
#     #         manual_durs.append(end_time - start_time)
#     #
#     # manual_dur_avg = sum(manual_durs)/len(manual_durs)

#     assert manual_dur >= vmap_dur
#        assert np.allclose(outputs.asnumpy(), expect.asnumpy())
#     print("Manual end to end perf: {}, execution perf: {}".format(
#         manual_e2e_dur, manual_dur))
#     print("Vmap end to end perf: {}, execution perf: {}".format(
#         vmap_e2e_dur, vmap_dur))

#     # Manual end to end perf: 0.18531527000232018, execution perf: 0.0005640182999923127
#     # Vmap end to end perf: 0.1242639500014775, execution perf: 0.0003439396968675246
