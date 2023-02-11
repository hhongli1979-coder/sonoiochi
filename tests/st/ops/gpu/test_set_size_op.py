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
from mindspore import context
from mindspore.nn import Cell
from mindspore import Tensor
from mindspore.ops.operations.sparse_ops import SetSize


class SetSizeNet(Cell):
    def __init__(self, validate_indices=True):
        super(SetSizeNet, self).__init__()
        self.setsize = SetSize(validate_indices=validate_indices)

    def construct(self, set_indices, set_values, set_shape):
        return self.setsize(set_indices, set_values, set_shape)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_setsize_graph():
    """
    Feature: setsize gpu kernel
    Description: Number of unique elements along last dimension of input set.
    Expectation: match to tensorflow benchmark.
    """

    setsize_test = SetSizeNet(validate_indices=True)
    set_indices = Tensor(np.array([[0, 1], [1, 2]]).astype(np.int64))
    set_values = Tensor(np.array([1, 2]).astype(np.int64))
    set_shape = Tensor(np.array([3, 4]).astype(np.int64))
    expect = Tensor([1, 1, 0])
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    output = setsize_test(set_indices=set_indices, set_values=set_values, set_shape=set_shape)
    assert (output.asnumpy() == expect.asnumpy()).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_setsize_pynative():
    """
    Feature: setsize gpu kernel
    Description: Number of unique elements along last dimension of input set.
    Expectation: match to tensorflow benchmark.
    """

    setsize_test = SetSizeNet(validate_indices=True)
    set_indices = Tensor(np.array([[0, 1], [1, 2]]).astype(np.int64))
    set_values = Tensor(np.array([1, 2]).astype(np.int64))
    set_shape = Tensor(np.array([3, 4]).astype(np.int64))
    expect = Tensor([1, 1, 0])
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    output = setsize_test(set_indices=set_indices, set_values=set_values, set_shape=set_shape)
    assert (output.asnumpy() == expect.asnumpy()).all()
    