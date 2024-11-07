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
import pytest
import mindspore
import mindspore.nn as nn
from mindspore import mint
import mindspore.context as context
from tests.st.utils import test_utils
from tests.mark_utils import arg_mark
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return mindspore.Tensor(np.random.randint(-500, 500, size=shape), dtype)


@test_utils.run_with_cell
def pixel_shuffle_forward_func(input_x, upscale_factor):
    net = mint.nn.functional.pixel_shuffle
    return net(input_x, upscale_factor)


class PixelShuffleNet(nn.Cell):
    """PixelShuffleNet"""

    def __init__(self):
        super(PixelShuffleNet, self).__init__()
        self.pixel = nn.PixelShuffle(2)

    def construct(self, x):
        output = self.pixel(x)
        return output


@arg_mark(plat_marks=['platform_ascend'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_pixel_shuffle_std(mode):
    """
    Feature: Test PixelShuffle
    Description: Test the functionality of PixelShuffle
    Expectation: Success
    """
    context.set_context(mode=mode)
    input_x = generate_random_input((8, 4, 2, 1), mindspore.float32)
    output = pixel_shuffle_forward_func(input_x, 2)
    shufflenet = PixelShuffleNet()
    expect_output = shufflenet(input_x)
    assert np.allclose(output.asnumpy(), expect_output.asnumpy())


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_pixel_shuffle_dynamic():
    """
    Feature: test pixel_shuffle_dynamic.
    Description: test auto grad of op PixelShuffle.
    Expectation: expect correct result.
    """
    input_1 = generate_random_input((8, 4, 2, 1), mindspore.float32)
    upscale_factor1 = 2
    input_2 = generate_random_input((9, 9, 4, 2, 1), mindspore.float32)
    upscale_factor2 = 3
    # dynamic string is not supported
    TEST_OP(pixel_shuffle_forward_func, [[input_1, upscale_factor1],
                                         [input_2, upscale_factor2]], 'pixel_shuffle', disable_yaml_check=True)
