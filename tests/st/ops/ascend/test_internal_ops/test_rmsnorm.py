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
import numpy as np
import pytest

from mindspore import context, Tensor, nn, ops


class RmsNormNet(nn.Cell):
    def __init__(self, eps=1e-6):
        super(RmsNormNet, self).__init__()
        self.rmsnorm = ops.RmsNorm(eps)

    def construct(self, input_x, gamma):
        return self.rmsnorm(input_x, gamma)


def compute_np_rmsnorm(x, gamma, eps=1e-6):
    ori_dtype = x.dtype
    x = x.astype(np.float32)
    gamma = gamma.astype(np.float32)
    output = x / np.sqrt(np.mean(np.power(x, 2), -1, keepdims=True) + eps) * gamma
    output = output.astype(ori_dtype)
    return output


def rmsnorm_net(input_params_shape, dtype, is_dynamic=False):
    os.environ['GRAPH_OP_RUN'] = "1"
    os.environ["MS_ENABLE_INTERNAL_KERNELS"] = "on"
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

    net = RmsNormNet()

    input_np_x = np.random.randn(*input_params_shape).astype(dtype)
    input_np_gamma = np.random.randn(input_params_shape[1]).astype(dtype)

    input_x = Tensor(input_np_x)
    input_gamma = Tensor(input_np_gamma)

    if is_dynamic:
        input_x_dyn = Tensor(shape=(None, None), dtype=input_x.dtype)
        gamma_dyn = Tensor(shape=(None,), dtype=input_gamma.dtype)
        net.set_inputs(input_x_dyn, gamma_dyn)

    output = net(input_x, input_gamma)[0]

    del os.environ['GRAPH_OP_RUN']
    del os.environ["MS_ENABLE_INTERNAL_KERNELS"]

    output_np = output.asnumpy()
    expected = compute_np_rmsnorm(input_np_x, input_np_gamma)
    decimal = 5 if dtype == np.float32 else 2
    np.testing.assert_array_almost_equal(output_np, expected, decimal=decimal)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('np_dtype', [np.float16, np.float32])
@pytest.mark.parametrize('dynamic_shape', [True, False])
def test_rmsnorm_fp16(np_dtype, dynamic_shape):
    """
    Feature: test rmsnorm operator in graph mode
    Description: test rmsnorm fp16.
    Expectation: the result is correct
    """
    input_params_shape = (4096, 128)
    rmsnorm_net(input_params_shape, np_dtype, dynamic_shape)
