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

import mindspore as ms
from mindspore import nn, ops, Tensor, Parameter
from mindspore.ops.operations.math_ops import SilentCheck


class ASDCell(nn.Cell):
    def __init__(self,):
        super().__init__()
        self.check_op = SilentCheck(
            c_min_steps=8, c_thresh_l1=1e6, c_coeff_l1=1e5, c_thresh_l2=1e4, c_coeff_l2=5e3)
        self.pre_val = Parameter(
            Tensor(0, ms.dtype.float32), requires_grad=False)
        self.min_val = Parameter(
            Tensor(0, ms.dtype.float32), requires_grad=False)
        self.max_val = Parameter(
            Tensor(0, ms.dtype.float32), requires_grad=False)
        self.cnt = Parameter(Tensor(0, ms.dtype.int32), requires_grad=False)

    def construct(self, x):
        feat = ops.norm(x)
        feat = self.check_op(feat, x, self.pre_val,
                             self.min_val, self.max_val, self.cnt)
        return feat


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_silecheck_side_effect():
    """
    Feature: test SilentCheck side effect.
    Description: test float32 input side effect.
    Expectation: compare the result with exception value.
    """
    net = ASDCell()
    x = Tensor(np.ones((2, 2)).astype(np.float32))
    net(x)
    max_target = np.array(2.0)
    min_target = np.array(0.0)
    pre_target = np.array(2.0)
    cnt_target = np.array(0.0)
    assert np.allclose(net.max_val.asnumpy(), max_target)
    assert np.allclose(net.min_val.asnumpy(), min_target)
    assert np.allclose(net.pre_val.asnumpy(), pre_target)
    assert np.allclose(net.cnt.asnumpy(), cnt_target)
