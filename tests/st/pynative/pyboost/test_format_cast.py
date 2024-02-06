# Copyright 2023 Huawei Technologies Co., Ltd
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

import pytest
import mindspore
from mindspore import Tensor
from mindspore import ops, nn
import numpy as np


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_acl_to_aclnn_basic_format_to_nd_cast():
    """
    Feature: test special_format_to_nd cast
    Description: test special_format_to_nd cast by pyboost
    Expectation: success
    """
    x = Tensor(np.ones([10, 32, 32, 32]), mindspore.float32)
    weight = Tensor(np.ones([32, 32, 3, 3]), mindspore.float32)
    conv2d = ops.Conv2D(out_channel=32, kernel_size=3, pad_mode="pad", pad=(4, 10, 4, 10))
    output = conv2d(x, weight)
    y = Tensor(np.ones([10, 32, 44, 44]), mindspore.float32)
    output_a = ops.add(output, y)
    assert output_a.shape == (10, 32, 44, 44)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_acl_to_aclnn_special_format_to_nd_cast():
    """
    Feature: test special_format_to_nd cast
    Description: test special_format_to_nd cast by pyboost
    Expectation: success
    """
    os.environ['MS_FORMAT_MODE'] = '0'

    class Net(nn.Cell):
        def construct(self, x, w):
            return ops.conv2d(x, w, None, (1, 1), 'pad', (1, 1), (1, 1), 1)

    x_np = np.random.randn(2, 4, 5, 5).astype(np.float32)
    w_np = np.random.randn(2, 4, 3, 3).astype(np.float32)

    x = Tensor(x_np)
    w = Tensor(w_np)
    net = Net()
    mindspore.set_context(device_target='CPU')
    out_c = net(x, w)
    out_c_add = ops.add(out_c, Tensor(np.ones([1]), mindspore.float32))

    mindspore.set_context(device_target='Ascend')
    out_d = net(x, w)
    out_d_add = ops.add(out_d, Tensor(np.ones([1]), mindspore.float32))
    error = 1.0e-2
    assert np.allclose(out_c.asnumpy(), out_d.asnumpy(), error, error)
    assert np.allclose(out_c_add.asnumpy(), out_d_add.asnumpy(), error, error)
    del os.environ['MS_FORMAT_MODE']
