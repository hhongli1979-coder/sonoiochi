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
import numpy as np
import torch
import pytest
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops.operations.math_ops as P
from mindspore import Tensor
from mindspore.common.api import ms_function


class ModeNet(nn.Cell):
    def __init__(self, dim=-1, keepdim=False):
        super(ModeNet, self).__init__()
        self.mode = P.Mode(dim=dim,keepdim=keepdim)

    @ms_function
    def construct(self, input_x):
        return self.mode(input_x)



def mode(dim, keepdim,loss):
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    array = np.random.uniform(0, 100, (2,2,3))
    input_x_ms = Tensor(array)
    input_x_torch = torch.tensor(array)
    mode_net = ModeNet(dim, keepdim)
    mode_output = mode_net(input_x_ms)
    mode_expect = torch.mode(input_x_torch, dim=dim, keepdim=keepdim)
    '''
    print("mode_output:")
    print(mode_output)
    print("\n")
    print("mode_expect:")
    print(mode_expect)
    '''
    assert np.allclose(mode_output[0].asnumpy(), mode_expect[0].numpy(),loss)
    assert np.allclose(mode_output[1].asnumpy(), mode_expect[1].numpy(),loss)


def mode_pynative(dim,keepdim,loss):
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    array=np.random.uniform(0,100,(2,2,3))
    input_x_ms = Tensor(array)
    input_x_torch = torch.tensor(array)
    mode_net = ModeNet(dim, keepdim)
    mode_output = mode_net(input_x_ms)
    mode_expect = torch.mode(input_x_torch, dim=dim, keepdim=keepdim)
    '''
    print("mode_output:")
    print(mode_output)
    print("\n")
    print("mode_expect:")
    print(mode_expect)
    '''
    assert np.allclose(mode_output[0].asnumpy(), mode_expect[0].numpy(),loss)
    assert np.allclose(mode_output[1].asnumpy(), mode_expect[1].numpy(),loss)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_mode_graph_0_false():
    """
    Feature: ALL To ALL
    Description: test cases for Mode
    Expectation: the result match to torch
    """
    mode(dim=2, keepdim=False,loss=1.0e-5)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_mode_pynative_0_true():
    """
    Feature: ALL To ALL
    Description: test cases for Mode
    Expectation: the result match to torch
    """
    mode_pynative(dim=2, keepdim=True,loss=1.0e-5)