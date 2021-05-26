# Copyright 2021 Huawei Technologies Co., Ltd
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
from mindspore import Tensor
from mindspore import nn
from mindspore.ops import operations as P
from mindspore.ops import composite as C

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


class SparseToDenseNet(nn.Cell):
    def __init__(self):
        super(SparseToDenseNet, self).__init__()
        self.sparse_to_dense = P.SparseToDense()

    def construct(self, indices, values, sparse_shape):
        return self.sparse_to_dense(indices, values, sparse_shape)


class GradNet(nn.Cell):
    def __init__(self, network):
        super(GradNet, self).__init__()
        self.grad = C.GradOperation(get_all=True, sens_param=True)
        self.network = network

    def construct(self, indices, values, sparse_shape, sense):
        return self.grad(self.network)(indices, values, sparse_shape, sense)


def judge_result_correct(result, expect):
    assert result.dtype == expect.dtype
    assert result.shape == expect.shape
    assert np.allclose(result, expect)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu_training
@pytest.mark.env_onecard
def test_sparse_to_dense_int64():
    indices = np.array([[0, 1], [1, 2]]).astype(np.int32)
    values = np.array([7, 8]).astype(np.int64)
    sparse_shape = (3, 3)
    forward_net = SparseToDenseNet()
    forward_output = forward_net(Tensor(indices), Tensor(values), sparse_shape)
    expect_forward_output = np.array([[0, 7, 0],
                                      [0, 0, 8],
                                      [0, 0, 0]]).astype(np.int64)
    judge_result_correct(forward_output.asnumpy(), expect_forward_output)

    grad_net = GradNet(forward_net)
    sense = Tensor(np.arange(9).reshape((3, 3)).astype(np.int64))
    grad_output = grad_net(Tensor(indices), Tensor(values), sparse_shape, sense)
    expect_grad_output = np.array([1, 5]).astype(np.int64)
    judge_result_correct(grad_output[1].asnumpy(), expect_grad_output)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu_training
@pytest.mark.env_onecard
def test_sparse_to_dense_float16():
    indices = np.array([[0, 1], [1, 2], [2, 3]]).astype(np.int32)
    values = np.array([6.5, 7.5, 9.5]).astype(np.float16)
    sparse_shape = (3, 4)
    forward_net = SparseToDenseNet()
    forward_output = forward_net(Tensor(indices), Tensor(values), sparse_shape)
    expect_forward_output = np.array([[0, 6.5, 0, 0],
                                      [0, 0, 7.5, 0],
                                      [0, 0, 0, 9.5]]).astype(np.float16)
    judge_result_correct(forward_output.asnumpy(), expect_forward_output)

    grad_net = GradNet(forward_net)
    sense = Tensor(np.arange(12).reshape((3, 4)).astype(np.float16) + 0.8)
    grad_output = grad_net(Tensor(indices), Tensor(values), sparse_shape, sense)
    expect_grad_output = np.array([1.8, 6.8, 11.8]).astype(np.float16)
    judge_result_correct(grad_output[1].asnumpy(), expect_grad_output)
