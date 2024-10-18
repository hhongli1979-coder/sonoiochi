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
# ==============================================================================
import pytest
from tests.mark_utils import arg_mark
import mindspore as ms
from mindspore import dtype as mstype
from mindspore import Tensor, ops, nn, context

context.set_context(mode=ms.GRAPH_MODE)

class Net(nn.Cell):
    def construct(self, x):
        x.add_(x)
        return x

class GradNetWrtX(nn.Cell):
    def __init__(self, net):
        super(GradNetWrtX, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation()

    def construct(self, x):
        gradient_function = self.grad_op(self.net)
        return gradient_function(x)


@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_tensor_inplace_add_grad():
    """
    Feature: Support tensor inplace in grad.
    Description: Support tensor inplace in grad.
    Expectation: Run success.
    """
    context.set_context(mode=ms.GRAPH_MODE, save_graphs=True)
    x = Tensor([1], dtype=mstype.float32)
    output = GradNetWrtX(Net())(x)
    print("output:", output)
    assert output == 1


@pytest.mark.skip(reason="unsupported")
@arg_mark(plat_marks=['platform_gpu', 'platform_ascend'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
def test_tensor_inplace_add_grad_check():
    """
    Feature: Support tensor inplace in grad.
    Description: Support tensor inplace in grad.
    Expectation: Run success.
    """
    class CheckNet(nn.Cell):
        def construct(self, x):
            loss = x + x
            x.add_(x)
            return loss

    context.set_context(mode=ms.GRAPH_MODE, save_graphs=True)
    x = Tensor([1], dtype=mstype.float32)
    output = GradNetWrtX(CheckNet())(x)
    print("output:", output)
    assert output == 1
