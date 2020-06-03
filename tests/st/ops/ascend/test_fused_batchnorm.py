# Copyright 2019 Huawei Technologies Co., Ltd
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
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like
import mindspore.nn as nn
from mindspore.common.api import ms_function
import numpy as np

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common.api import ms_function
from mindspore.common.initializer import initializer
import mindspore.common.dtype as DT
from mindspore.common.parameter import Parameter
from mindspore.ops import operations as P

from mindspore.ops.composite import GradOperation
from mindspore.nn.layer.normalization import BNTrainingUpdate
context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


def tuple_sum(input_list, axis):
    out = []
    for tensor in input_list:
        out.append(sum(tensor, axis, True))
    return out


'''
    .INPUT(grads, TensorType({DT_FLOAT16,DT_FLOAT}))
    .INPUT(x, TensorType({DT_FLOAT16,DT_FLOAT}))
    .INPUT(batch_mean, TensorType({DT_FLOAT}))
    .INPUT(batch_variance, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 0.0001)
    .OUTPUT(diff_scale, TensorType({DT_FLOAT}))
    .OUTPUT(diff_offset, TensorType({DT_FLOAT}))
'''


class BNTrainingUpdateGrad(nn.cell.Composite):
    def __init__(self, epsilon=0.0001):
        super(BNTrainingUpdateGrad, self).__init__()
        self.epsilon = epsilon
        self.cast = P.Cast()
        self.mul = P.Mul()
        self.reshape = P.Reshape()
        self.add = P.TensorAdd()
        self.sqrt = P.Square()
        self.div = P.Div()
        self.dtype = P.DType()
        self.shape = P.Shape()

    def construct(self, grads, x, batch_mean, batch_variance):
        shape_x = self.shape(x)
        axis = [0, 2, 3]

        if self.dtype(grads) == DT.float16:
            grads = self.cast(grads, DT.float32)
        if self.dtype(x) == DT.float16:
            x = self.cast(x, DT.float32)
        batch_mean_inverse = self.mul(batch_mean, -1)
        input_mean = self.reshape(batch_mean_inverse, shape_x)
        x_sub = self.add(x, input_mean)

        data_adds = self.add(batch_variance, self.epsilon)
        data_rsqrt = self.sqrt(data_adds)
        shape_var = self.shape(batch_variance)
        data_cast = self.reshape(1.0, shape_var)
        data_rsqrts = self.div(data_cast, data_rsqrt)
        rsqrts_broadcast = self.reshape(data_rsqrts, shape_x)
        x_norm = self.mul(x_sub, rsqrts_broadcast)

        scale_mul = self.mul(grads, x_norm)

        return tuple_sum([scale_mul, grads], axis)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.bn = P.FusedBatchNorm()
        self.scale = Parameter(initializer('ones', [64]), name='scale')
        self.b = Parameter(initializer('zeros', [64]), name='b')
        self.mean = Parameter(initializer('ones', [64]), name='mean')
        self.variance = Parameter(initializer('zeros', [64]), name='variance')

    def construct(self, x):
        return self.bn(x, self.scale, self.b, self.mean, self.variance)[0]


class Net1(nn.Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.bn = BNTrainingUpdate()
        self.sum = Parameter(initializer('ones', [64]), name='sum')
        self.square_sum = Parameter(initializer('ones', [64]), name='square_sum')
        self.scale = Parameter(initializer('ones', [64]), name='scale')
        self.offset = Parameter(initializer('zeros', [64]), name='offset')
        self.mean = Parameter(initializer('ones', [64]), name='mean')
        self.variance = Parameter(initializer('zeros', [64]), name='variance')

    def construct(self, x):
        return self.bn(x, self.sum, self.square_sum, self.scale, self.offset, self.mean, self.variance)[0]


def test_net():
    x = np.random.randn(1, 64, 112, 112).astype(np.float32)
    bn = Net()
    sens = np.random.randn(1, 64, 112, 112).astype(np.float32)
    grad = GradOperation(name="get_all", get_all=True, sens_param=True)
    output1 = grad(bn)(Tensor(x), Tensor(sens))
    print("***********x*********")
    print(x)

    print("***********output y*********")


def test_net1():
    x = np.random.randn(32, 64, 112, 112).astype(np.float32)
    bn = Net1()
    print("backword direction+++++++++++++++++++++++++++++++++++++++")
    grad = GradOperation(name="get_all", get_all=True, sens_param=True)
    output1 = grad(bn)(Tensor(x), Tensor(sens))
    print("========================================================")
    print(output1)


# test_net()
test_net1()
