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

import torch
import numpy as np
import pytest
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops.operations.math_ops as P
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.common.api import ms_function


class PolarNet(nn.Cell):
    def __init__(self):
        super(PolarNet, self).__init__()
        self.polar = P.Polar()

    @ms_function
    def construct(self, ms_abs, ms_angle):
        return self.polar(ms_abs, ms_angle)


def get_dtype(dtype="float32"):
    if dtype == "float32":
        nptype = np.float32
        msptype = mstype.float32
        pttype = torch.float32
    elif dtype == "float64":
        nptype = np.float64
        msptype = mstype.float64
        pttype = torch.float64
    else:
        print("The attr 'dtype' must in [float32, float64]")
    return nptype, msptype, pttype


def polar(dtype, loss):
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    nptype, msptype, pttype = get_dtype(dtype)
    np_abs = np.array([1, 2, 3, 4]).astype(nptype)
    np_angle = np.array([np.pi/2, 5*np.pi/4, 3*np.pi/2, 2*np.pi/3]).astype(nptype)
    ms_abs = Tensor(np_abs, dtype=msptype)
    ms_angle = Tensor(np_angle, dtype=msptype)
    print("msabs:",ms_abs)
    print("msangle:",ms_angle)
    torch_abs = torch.tensor(np_abs, dtype=pttype)
    torch_angle = torch.tensor(np_angle, dtype=pttype)
    print("pytorchabs:",torch_abs)
    print("pytorchangle:",torch_angle)
    Polar_ = PolarNet()
    polar_output = Polar_(ms_abs, ms_angle)
    polar_expect = torch.polar(torch_abs, torch_angle)
    print("out_pytorch:",polar_expect)
    print("out_msp:",polar_output)
    assert np.allclose(polar_output.asnumpy(), polar_expect.numpy(), loss, loss)


def polar_pynative(dtype, loss):
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    nptype, msptype, pttype = get_dtype(dtype)
    np_abs = np.array([1, 2, 3, 4]).astype(nptype)
    np_angle = np.array([np.pi/2, 5*np.pi/4, 3*np.pi/2, 2*np.pi/3]).astype(nptype)
    ms_abs = Tensor(np_abs, dtype=msptype)
    ms_angle = Tensor(np_angle, dtype=msptype)
    print("msabs:",ms_abs)
    print("msangle:",ms_angle)
    torch_abs = torch.tensor(np_abs, dtype=pttype)
    torch_angle = torch.tensor(np_angle, dtype=pttype)
    print("pytorchabs:",torch_abs)
    print("pytorchangle:",torch_angle)
    Polar_ = P.Polar()
    polar_output = Polar_(ms_abs, ms_angle)
    polar_expect = torch.polar(torch_abs, torch_angle)
    print("out_pytorch:",polar_expect)
    print("out_msp:",polar_output)
    assert np.allclose(polar_output.asnumpy(), polar_expect.numpy(), loss, loss)

'''
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_polar_graph_float():
    """
    Feature: ALL To ALL
    Description: test cases for CholeskyInverse
    Expectation: the result match to numpy
    """
    polar("float32", loss=1.0e-4)
'''

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_polar_pynative_double():
     """
     Feature: ALL To ALL
     Description: test cases for CholeskyInverse
     Expectation: the result match to numpy
     """
     polar_pynative("float64", loss=1.0e-5)


