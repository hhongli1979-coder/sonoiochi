# Copyright 2025 Huawei Technologies Co., Ltd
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
import mindspore as ms
from mindspore import nn, ops
from mindspore.ops.auto_generate import PixelShuffle
from tests.mark_utils import arg_mark

pixel_shuffle = PixelShuffle()

@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_pixel_shuffle():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    def func(x, upscale_factor):
        return pixel_shuffle(x, upscale_factor)

    x = ms.Tensor(np.arange(3 * 2 * 9 * 4 * 4).reshape((3, 2, 9, 4, 4)), ms.int32)
    out_graph = ms.jit(func)(x, 3)
    out_pynative = func(x, 3)
    out_nn = nn.PixelShuffle(3)(x)
    assert out_graph.shape == (3, 2, 1, 12, 12)
    assert (out_graph == out_pynative).all()
    assert (out_graph == out_nn).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_grad():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        def construct(self, x, upscale_factor):
            return pixel_shuffle(x, upscale_factor)

    class CompareNet(nn.Cell):
        def construct(self, x, upscale_factor):
            return nn.PixelShuffle(upscale_factor)(x)

    class GradNet(nn.Cell):
        def __init__(self, net):
            super(GradNet, self).__init__()
            self.net = net
            self.grad_op = ops.GradOperation(get_all=True)

        def construct(self, *x):
            gradient_function = self.grad_op(self.net)
            return gradient_function(*x)

    ms.set_context(mode=ms.GRAPH_MODE)
    x = ms.Tensor(np.arange(3 * 2 * 9 * 4 * 4).reshape((3, 2, 9, 4, 4)), ms.int32)
    grad_out = GradNet(Net())(x, 3)
    expect = GradNet(CompareNet())(x, 3)
    assert (grad_out[0] == expect[0]).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_valid_input():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, upscale_factor):
        return pixel_shuffle(x, upscale_factor)

    with pytest.raises(TypeError) as raise_info:
        func(1, 3)
    assert "Failed calling PixelShuffle with \"input=Int64\"" in str(raise_info.value)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_valid_upscale_factor():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, upscale_factor):
        return pixel_shuffle(x, upscale_factor)

    with pytest.raises(TypeError) as raise_info:
        x = ms.Tensor(np.arange(3 * 2 * 9 * 4 * 4).reshape((3, 2, 9, 4, 4)), ms.int32)
        func(x, 3.0)
    assert "Failed calling PixelShuffle with \"upscale_factor=Float32\"" in str(raise_info.value)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_negative_upscale_factor():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, upscale_factor):
        return pixel_shuffle(x, upscale_factor)

    with pytest.raises(ValueError) as raise_info:
        x = ms.Tensor(np.arange(3 * 2 * 9 * 4 * 4).reshape((3, 2, 9, 4, 4)), ms.int32)
        func(x, -1)
    assert "For 'PixelShuffle', the 'upscale_factor' must be > 0." in str(raise_info.value)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_valid_dimension():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, upscale_factor):
        return pixel_shuffle(x, upscale_factor)

    with pytest.raises(ValueError) as raise_info:
        x = ms.Tensor(np.arange(3 * 2).reshape((3, 2)), ms.int32)
        func(x, 3)
    assert "PixelShuffle expects input to have at least 3 dimensions" in str(raise_info.value)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_not_divisible():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, upscale_factor):
        return pixel_shuffle(x, upscale_factor)

    with pytest.raises(ValueError) as raise_info:
        x = ms.Tensor(np.arange(3 * 2 * 9 * 4).reshape((3, 2, 9, 4)), ms.int32)
        func(x, 5)
    assert "For 'PixelShuffle', the length of third to last dimension is not divisible" in str(raise_info.value)


@pytest.mark.skip
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_asnumpy():
    """
    Feature: Meta DSL
    Description: Test PixelShuffle with Meta DSL.
    Expectation: No exception.
    """
    @ms.jit
    def func(x, upscale_factor):
        return pixel_shuffle(ms.Tensor(x.asnumpy()), upscale_factor)

    x = ms.Tensor(np.arange(3 * 2 * 9 * 4 * 4).reshape((3, 2, 9, 4, 4)), ms.int32)
    out = func(x, 3)
    assert out.shape == (3, 2, 1, 12, 12)
