# Copyright 2020 Huawei Technologies Co., Ltd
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
import mindspore as ms
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype


context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")


class Net(nn.Cell):
    def __init__(self, use_nesterov):
        super(Net, self).__init__()
        self.sparse_apply_momentum = P.SparseApplyMomentum(use_nesterov=use_nesterov, use_locking=False)

    def construct(self, var, accum, lr, grad, indices, momentum):
        out = self.sparse_apply_momentum(var, accum, lr, grad, indices, momentum)
        return out


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_sparseapplymomentum_fp16_int32():
    """
    Feature: SparseApplyAdagrad gpu op
    Description: Test output for fp32 dtype
    Expectation: Output matching expected values
    """
    var = Tensor(np.array([[4.1, 7.2], [1.1, 3.0]]).astype(np.float16))
    accum = Tensor(np.array([[2.2, 3.0], [3.1, 0.5]]).astype(np.float16))
    lr = Tensor(0.01, mstype.float16)
    grad = Tensor(np.array([[0.3, 0.2], [0.4, 0.1]]).astype(np.float16))
    indices = Tensor([0, 1], ms.int32)
    momentum = Tensor(0.99, mstype.float16)
    sparse_apply_momentum = Net(use_nesterov=False)
    var_out = sparse_apply_momentum(var, accum, lr, grad, indices, momentum)
    var_expect = np.array([[4.08, 7.168], [1.064, 2.994]]).astype(np.float16)
    assert np.all(var_out.asnumpy() == var_expect)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_sparseapplymomentum_fp32_int32():
    """
    Feature: SparseApplyAdagrad gpu op
    Description: Test output for fp32 dtype
    Expectation: Output matching expected values
    """
    var = Tensor(np.array([[4.1, 7.2], [1.1, 3.0]]).astype(np.float32))
    accum = Tensor(np.array([[2.2, 3.0], [3.1, 0.5]]).astype(np.float32))
    lr = Tensor(0.01, mstype.float32)
    grad = Tensor(np.array([[0.3, 0.2], [0.4, 0.1]]).astype(np.float32))
    indices = Tensor([0, 1], ms.int32)
    momentum = Tensor(0.99, mstype.float32)
    sparse_apply_momentum = Net(use_nesterov=False)
    var_out = sparse_apply_momentum(var, accum, lr, grad, indices, momentum)
    var_expect = np.array([[4.07522, 7.1682997], [1.06531, 2.99405]]).astype(np.float32)
    assert np.all(var_out.asnumpy() == var_expect)
