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
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype  
import pytest


class NetResizeBicubic(nn.Cell):
    def __init__(self):
        super(NetResizeBicubic, self).__init__()
        align_corners = False
        half_pixel_centers = False
        self.resize_bicubic = P.ResizeBicubic(align_corners, half_pixel_centers)
        
    def construct(self, images, size):
        return self.resize_bicubic(images, size)
        

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_resize_bicubic_graph():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    types = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64, np.float16, np.float32]
    for type_i in types:
        images = Tensor(np.array([1, 2, 3, 4]).reshape(1, 2, 2, 1).astype(type_i))
        size = Tensor([1, 4], mstype.int32)
        net = NetResizeBicubic()
        output = net(images, size)
        expect_type = output.asnumpy().dtype
        expect = np.array([1, 1.5, 2, 2.09375]).reshape(1, 1, 4, 1).astype(np.float32)
        assert expect_type == 'float32'
        assert (output.asnumpy() == expect).all()
       

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_resize_bicubic_graph_float64():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    images = Tensor(np.array([1, 2, 3, 4]).reshape(1, 2, 2, 1).astype(np.float64))
    size = Tensor([1, 4], mstype.int32)
    net = NetResizeBicubic()
    output = net(images, size)
    expect_type_2 = output.asnumpy().dtype
    expect = np.array([1, 1.5, 2, 2.09375]).reshape(1, 1, 4, 1).astype(np.float64)
    assert expect_type_2 == 'float64'
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_resize_bicubic_pynative():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    types_2 = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.int64, np.float16, np.float32]
    for type_i in types_2:
        images = Tensor(np.array([1, 2, 3, 4]).reshape(1, 2, 2, 1).astype(type_i))
        size = Tensor([1, 4], mstype.int32)
        net = NetResizeBicubic()
        output = net(images, size)
        expect_type_3 = output.asnumpy().dtype
        expect = np.array([1, 1.5, 2, 2.09375]).reshape(1, 1, 4, 1).astype(np.float32)
        assert expect_type_3 == 'float32'
        assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_resize_bicubic_pynative_float64():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
    images = Tensor(np.array([1, 2, 3, 4]).reshape(1, 2, 2, 1).astype(np.float64))
    size = Tensor([1, 4], mstype.int32)
    net = NetResizeBicubic()
    output = net(images, size)
    expect_type_4 = output.asnumpy().dtype
    expect = np.array([1, 1.5, 2, 2.09375]).reshape(1, 1, 4, 1).astype(np.float64)
    assert expect_type_4 == 'float64'
    assert (output.asnumpy() == expect).all()


