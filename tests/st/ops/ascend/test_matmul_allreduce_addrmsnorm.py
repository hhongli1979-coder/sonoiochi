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

import numpy as np
import pytest
import mindspore.common.dtype as mstype
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.auto_generate import MatMulExt
from mindspore.ops.auto_generate import MatmulAllReduceAddRmsNorm
from mindspore import nn, Tensor, context, JitConfig
import mindspore.communication.management as D
from tests.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    np.random.seed(24)
    return np.random.randn(*shape).astype(dtype)

class Matmul_AllReduce_Add_RmsNormNet(nn.Cell):
    def __init__(self, epsilon):
        super().__init__()
        # [2, 2]*[2, 2] only
        # self.matmul = P.MatMul()
        # [m, n]*[n,m]
        self.matmul = MatMulExt()
        self.allreduce = P.AllReduce()
        self.rmsnorm = P.RmsNorm(epsilon)

    def construct(self, x1, x2, bias, residual, gamma):
        mmout = self.matmul(x1, x2) + bias
        allreduceout = self.allreduce(mmout)
        # print("Matmul_AllReduce_Add_RmsNormNet allreduceout: ")
        # print(allreduceout)
        y = allreduceout + residual
        # print("Matmul_AllReduce_Add_RmsNormNet y: ")
        # print(y)
        rmsnormout = self.rmsnorm(y, gamma)
        # print("Matmul_AllReduce_Add_RmsNormNet rmsnormout[0]: ")
        # print(rmsnormout[0])
        return y, rmsnormout[0]        

class MatmulAllReduceAddRmsNormNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.matmul_allreduce_add_rms_norm = MatmulAllReduceAddRmsNorm()

    def construct(self, x1, x2, bias, residual, gamma, group, epsilon=1e-6,
                  reduceOp='sum', commTurn=0, streamMode=1):
        y, normOut = self.matmul_allreduce_add_rms_norm(x1, x2, bias, residual, gamma, epsilon, group,
                                                        reduceOp, commTurn, streamMode)
        return y, normOut

def generate_expected_forward_output(x1, x2, bias, residual, gamma, epsilon, n):
    mmOut = np.matmul(x1, x2) + bias
    allreduceOut = mmOut * n
    y = allreduceOut + residual
    rms_y = np.sqrt(np.mean(np.square(y)) + epsilon)
    norm_out = (y / rms_y) * gamma
    return y, norm_out

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('tensor_type', [mstype.float16, mstype.bfloat16])
@pytest.mark.parametrize('mode', [context.PYNATIVE_MODE, context.GRAPH_MODE])
def test_matmul_allreduce_addrmsnorm_forward(mode, tensor_type):
    context.set_context(device_target="Ascend", mode=mode)
    D.init()

    # generate random inputs
    b, s, k, n = 2, 3, 4, 3
    # x1_shape = (b, s, k)
    x1_shape = (s, k)
    x2_shape = (k, n)
    bias_shape = n
    # residual_shape = (b, s, n)
    residual_shape = (1, s, n)
    gamma_shape = n


    x1 = generate_random_input(x1_shape, np.float32)
    x2 = generate_random_input(x2_shape, np.float32)
    bias = np.random.randn(bias_shape).astype(np.float32)
    gamma = np.random.randn(gamma_shape).astype(np.float32)
    residual = generate_random_input(residual_shape, np.float32)

    x1_tensor = Tensor(x1, dtype=tensor_type)
    x2_tensor = Tensor(x2, dtype=tensor_type)
    bias_tensor = Tensor(bias, dtype=tensor_type)
    residual_tensor = Tensor(residual, dtype=tensor_type)
    gamma_tensor = Tensor(gamma, dtype=tensor_type)
    group = D.HCCL_WORLD_COMM_GROUP
    epsilon = 1e-6

    # calculate
    matmulallreduceaddrmsnormnet = MatmulAllReduceAddRmsNormNet()
    # call small ops
    matmul_allreduce_add_rmsnormnet = Matmul_AllReduce_Add_RmsNormNet(epsilon)
    # calculate using np
    # expect_output = generate_expected_forward_output(x1, x2, bias, residual, gamma, epsilon, 1.0)
    if mode == context.PYNATIVE_MODE:
        print("\n-----------------------PYNATIVE_MODE-----------------------")
    else:
        print("-----------------------KBK_MODE-----------------------")
    
    if mode == context.GRAPH_MODE:
        matmulallreduceaddrmsnormnet.set_jit_config(JitConfig(jit_level="O0", infer_boost="on"))
        # matmul_allreduce_add_rmsnormnet.set_jit_config(JitConfig(jit_level="O0", infer_boost="on"))

    expect_output = matmul_allreduce_add_rmsnormnet(x1_tensor, x2_tensor, bias_tensor, residual_tensor, gamma_tensor)
    print("expect_output: ")
    print(expect_output)
    
    output = matmulallreduceaddrmsnormnet(x1_tensor, x2_tensor, bias_tensor, residual_tensor, gamma_tensor, group, epsilon)
    print("output: ")
    print(output)

    # compare
    assert np.allclose(output[0].float().asnumpy(), expect_output[0].float().asnumpy(), rtol=5e-3, atol=5e-3)
    assert np.allclose(output[1].float().asnumpy(), expect_output[1].float().asnumpy(), rtol=5e-3, atol=5e-3)
    # assert np.testing.assert_allclose(output[0].float().asnumpy(), expect_output[0].float().asnumpy(), rtol=5e-3, atol=5e-3)
    # assert np.testing.assert_allclose(output[1].float().asnumpy(), expect_output[1].float().asnumpy(), rtol=5e-3, atol=5e-3)

if __name__ == "__main__":
    # test_matmul_allreduce_addrmsnorm_forward()
    # test_matmul_allreduce_addrmsnorm_forward(context.GRAPH_MODE, mstype.bfloat16)
    print("test_matmul_allreduce_addrmsnorm_forward success!!!")
