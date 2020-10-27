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

import numpy as np

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F


_opt = C.MultitypeFuncGraph("opt")

@_opt.register("Function", "Tensor", "Tensor", "Tensor")
def do_opt(opt, gradient, param, moment1):
    success = True
    moment1 = moment1 + gradient
    success = F.depend(success, opt(param, moment1))
    return success

class Stage(nn.Cell):
    def __init__(self):
        super(Stage, self).__init__()
        self.mul = P.Mul()
        self.weight = Parameter(Tensor(np.ones([128, 256]), dtype=ms.float32), name="weight")

    def construct(self, x):
        x = self.mul(x, self.weight)
        x = self.mul(x, x)
        return x


class Driver(nn.Cell):
    def __init__(self):
        super(Driver, self).__init__()
        self.stage_1 = Stage()
        self.stage_2 = Stage()
        self.stage_1.stage = 0
        self.stage_2.stage = 1

    def construct(self, x):
        y = self.stage_1(x)
        z = self.stage_2(y)
        return z


class Opt(nn.Cell):
    def __init__(self, network):
        super(Opt, self).__init__()
        self.network = network
        self.map = C.HyperMap()

        self.params = network.trainable_params()
        self.weights = ParameterTuple(network.trainable_params())

        self.moment1 = self.weights.clone(prefix="moment1", init='zeros')
        self.grad = C.GradOperation(get_by_list=True, sens_param=True)
        self.opt = F.assign

    def construct(self, *x):
        moment1 = self.moment1
        gradients = self.grad(self.network, self.weights)(*x)
        success = self.map(F.partial(_opt, self.opt), gradients, self.weights, moment1)
        return success


def test_stage():
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True)
    
    driver = Driver()
    x = Tensor(np.ones([128, 256]), dtype=ms.float32)
    sens = Tensor(np.ones([128, 256]), dtype=ms.float32)
    driver(x)

    opt = Opt(driver)
    opt(x, sens)
