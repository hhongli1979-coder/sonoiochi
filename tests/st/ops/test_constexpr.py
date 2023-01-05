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
from __future__ import absolute_import
import pytest
from mindspore import nn
from mindspore import context
context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_calculate_expert_capacity():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.nn.transformer.moe import calculate_expert_capacity

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = calculate_expert_capacity

        def construct(self, k, tokens_per_group, capacity_factor, expert_dim):
            return self.func(k, tokens_per_group, capacity_factor, expert_dim)
    net = Net()
    assert net(10.1, 2.0, 3.3, 4) == 17


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_infer_out_shape():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.numpy.utils_const import _infer_out_shape

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _infer_out_shape

        def construct(self, *shape):
            return self.func(*shape)
    net = Net()
    assert net((5,), (6, 1), (7, 1, 5), (8, 1, 6, 1)) == (8, 7, 6, 5)


@pytest.mark.level1
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_canonicalize_axis():
    """
    Feature: ms_len_with_iterable_check func
    Description: Verify the result of ms_len_with_iterable_check
    Expectation: success
    """
    from mindspore.numpy.utils_const import _canonicalize_axis

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.func = _canonicalize_axis

        def construct(self, axis, ndim):
            return self.func(axis, ndim)
    net = Net()
    assert net(0, 2) == 0
