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
""" SGLD """

from mindspore.ops import functional as F, composite as C, operations as P
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore._checkparam import Validator as validator
from mindspore import Tensor
import mindspore.common.dtype as mstype
import mindspore.nn.probability.distribution as msd
import mindspore.ops as ops

from mindspore.nn.optim.optimizer import Optimizer
from mindspore.nn.optim.optimizer import opt_init_args_register
from mindspore.nn.probability.zhusuan.utils import check_type

import numpy as np

_sgld_opt = C.MultitypeFuncGraph("sgld_opt")


@_sgld_opt.register("Function", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt_ext(opt, momentum, learning_rate, gradient, weight, accum, stat):
    """Apply sgd optimizer to the weight parameter using Tensor."""
    success = True
    success = F.depend(success, opt(weight, gradient, learning_rate, accum, momentum, stat))
    return success


class SGLD(Optimizer):
    """
    The Stochastic gradient Langevin dynamics (SGLD) sampler. Since the gradient update scheme is 
    easily implemented by the Optimizer class. The sampler is actually an Optimizer.

    Check more details in: https://www.stats.ox.ac.uk/~teh/research/compstats/WelTeh2011a.pdf

    Args:
        params (List[Parameters]): The trainable parameters for the network.
        lerning_rate (Float): The inital learning rate for the sampler.
        learning_rate_min (Float): The minimal learning rate for the sampler. 
        step (Integer): The inital step that the sampler starts with. 
        lr_adjust (Float): The value to adjust the speed that the learning rate decreases. The larger value, 
            the more rapid decreasing speed. The value should lies in [0.5, 1], to ensure the theoretical 
            guarantee for the algorithm. However, the theoretical guarantee needs an infinity epoch number,
            in practice this parameter can be choosed more flexibly.

    Inputs:
        gradients: The gradients with respect to the parameters.

    """

    @opt_init_args_register
    def __init__(self, params, learning_rate=0.1, learning_rate_min=0., step=1, lr_adjust=0.6):

        check_type('learning rate', learning_rate, float)
        check_type('learning rate min', learning_rate_min, float)
        check_type('step', step, int)
        check_type('lr_adjust', lr_adjust, float)
        for param in params:
            check_type('param', param, Tensor)

        self.weight_decay = 0.0
        self.loss_scale = 1.0
        self._momentum = 0.0
        self.dampening = 0.0
        self.nesterov = False
        self.lr0 = learning_rate
        self.lr_adjust = lr_adjust

        self.step = step
        super(SGLD, self).__init__(learning_rate, params, self.weight_decay, self.loss_scale)

        self.opt = P.SGD(self.dampening, self.weight_decay, self.nesterov)
        self.momentum = Parameter(Tensor(self._momentum, mstype.float32), name="momentum")
        self.accum = self.parameters.clone(prefix="accum", init='zeros')
        self.stat = self.parameters.clone(prefix="stat", init='ones')


        self.normal_dist = msd.Normal(dtype=mstype.float32)
        self.a= Tensor(np.array([0.0], np.float32))
        self.print = ops.Print()
        self.fill = P.Fill()
        self.reshape = ops.Reshape()
        self.sqrt = ops.Sqrt()

    def construct(self, gradients):
        params = self.parameters
        accum = self.accum
        stat = self.stat
        gradients = self.gradients_centralization(gradients)
        gradients = self.scale_grad(gradients)


        _lrt = self.lr0 / self.step ** self.lr_adjust
        _lrt_sqrt = _lrt ** 0.5

        self.step = self.step + 1

        gradients_with_noise = ()
        for g in gradients:
            means = self.fill(mstype.float32, (1,), 0.)
            stds = self.fill(mstype.float32, (1,), _lrt_sqrt)
            epsilon = self.normal_dist('sample', g.shape, means, stds)
            epsilon = self.reshape(epsilon, g.shape)
            gradients_with_noise = gradients_with_noise + (g * 0.5 / self.step**self.lr_adjust + epsilon / self.lr0, )

        ## lr should equals to self.lr0
        lr = self.get_lr()

        self.step = self.step + 1

        if self.is_group_lr:
            success = self.hyper_map_reverse(F.partial(_sgld_opt, self.opt, self.momentum),lr, gradients_with_noise, params, accum, stat)
        else:
            success = self.hyper_map_reverse(F.partial(_sgld_opt, self.opt, self.momentum, lr), gradients_with_noise, params, accum, stat)
        return success




