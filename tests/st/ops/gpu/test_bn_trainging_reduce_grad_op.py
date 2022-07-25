# Copyright 2019-2021 Huawei Technologies Co., Ltd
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

import mindspore
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops.operations import _grad_ops as G
context.set_context(mode=context.GRAPH_MODE, device_target='GPU')


class BNTrainingReduceGrad(nn.Cell):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon
        self.bn_training_reduce_grad = G.BNTrainingReduceGrad(self.epsilon)

    def construct(self, grads, x_norm, diff_scale, diff_offset, scale, batch_mean, batch_variance):
        y = self.bn_training_reduce_grad(grads, x_norm, diff_scale, diff_offset, scale, batch_mean, batch_variance)
        return y


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cast_graph():
    """
    Feature: input type is float
    Description: test cases for bn_training_reduce_grad.
    Expectation: print the result.
    """
    grads = Tensor(np.ones([2, 1, 2, 2]), mindspore.float32)
    x_norm = Tensor(np.ones([2, 1, 2, 2]), mindspore.float32)
    diff_scale = Tensor(np.ones([1]), mindspore.float32)
    diff_offset = Tensor(np.ones([1]), mindspore.float32)
    scale = Tensor(np.ones([1]), mindspore.float32)
    batch_mean = Tensor(np.ones([1]), mindspore.float32)
    batch_variance = Tensor(np.ones([1]), mindspore.float32)
    epsilon = float(0.0001)
    bn_training_reduce_grad = BNTrainingReduceGrad(epsilon)
    output = bn_training_reduce_grad(grads, x_norm, diff_scale, diff_offset, scale, batch_mean, batch_variance)
    print(output)
