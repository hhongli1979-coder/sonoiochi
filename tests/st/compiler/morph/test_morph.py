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
# ==============================================================================

import numpy as np
import mindspore as ms
from mindspore import context, nn, ops, Tensor, Parameter
from mindspore.ops import operations as P
from tests.mark_utils import arg_mark

np_weight0 = np.array([1.0, 2.0, 3.0])
np_weight1 = np.array([4.0, 5.0, 6.0])
np_input_x = np.arrgy([7.0, 8.0, 9.0])

def infer_dtype(args):
    return args

def infer_shape(args):
    return args

def mul_by(*args):
    def inner(x):
        return args[0] * x
    return inner

NUMBER_100 = 100

class TestMorphNet(nn.Cell):
    def __init__(self):
        super(TestMorphNet, self).__init__()
        self.weight0 = Parameter(Tensor(np_weight0, ms.float32), name="weight0")
        self.weight1 = Parameter(Tensor(np_weight1, ms.float32), name="weight1")
        self.mul_by_100 = P.Morph(mul_by(NUMBER_100), infer_shape, infer_dtype)

    def construct(self, x):
        a = x * self.weight0
        b = self.mul_by_100(a)
        out = b * self.weight1
        return out

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_morph_graph_mode():
    """
    Feature: Morph Primitive
    Description: Test morph primitive for graph mode.
    Expectation: Run successfully.
    """
    context.set_context(mode=context.GRAPH_MODE)
    input_x = Tensor(np_input_x, ms.float32)
    net = TestMorphNet()
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    bwd_out = grad_net(input_x)
    x_grad = bwd_out[0][0].asnumpy()
    weight0_grad = bwd_out[1][0].asnumpy()
    weight1_grad = bwd_out[1][1].asnumpy()
    assert np.allclose(x_grad, np_weight1 * NUMBER_100 * np_weight0)
    assert np.allclose(weight0_grad, np_weight1 * NUMBER_100 * np_input_x)
    assert np.allclose(weight1_grad, np_input_x * np_weight0 * NUMBER_100)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_morph_pynative_mode():
    """
    Feature: Morph Primitive
    Description: Test morph primitive for pynative mode.
    Expectation: Run successfully.
    """
    context.set_context(mode=context.PYNATIVE_MODE)
    input_x = Tensor(np_input_x, ms.float32)
    net = TestMorphNet()
    grad_op = ops.GradOperation(get_all=True, get_by_list=True)
    grad_net = grad_op(net, net.trainable_params())
    with pytest.raises(RuntimeError) as e:
        grad_net(input_x)
    assert "Morph is only supported in GRAPH_MODE." in str(e.value)
