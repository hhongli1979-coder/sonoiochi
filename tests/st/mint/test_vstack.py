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
# ============================================================================
# pylint: disable=unused-variable
import numpy as np
import mindspore as ms
from mindspore import ops
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from tests.mark_utils import arg_mark

class Net(ms.nn.Cell):
    def construct(self, x, y):
        z = ops.vstack((x, y))
        return z


def generate_random_input(shape, dtype):
    return np.random.uniform(-1, 1, shape).astype(dtype)


def vstack_forward_func(x, y):
    return Net()(x, y)


def vstack_backward_func(x, y):
    net = Net()
    grad = ops.GradOperation(get_all=True)
    return grad(net)(x, y)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_vstack_dynamic_shape():
    """
    Feature: dynamic shape forward, backward features.
    Description: test acos forward with dynamic shape.
    Expectation: expect correct result.
    """
    tensor_x1 = ms.Tensor(generate_random_input((2, 5), np.float32))
    tensor_y1 = ms.Tensor(generate_random_input((6, 5), np.float32))

    tensor_x2 = ms.Tensor(generate_random_input((3, 4, 5), np.float32))
    tensor_y2 = ms.Tensor(generate_random_input((7, 4, 5), np.float32))

    TEST_OP(vstack_forward_func, [[tensor_x1, tensor_y1], [tensor_x2, tensor_y2]], 'vstack', disable_yaml_check=True,
            disable_mode=['GRAPH_MODE',])
