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
""" HMC """

from mindspore.ops import functional as F, composite as C, operations as P
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
from mindspore._checkparam import Validator as validator
from mindspore import Tensor
import mindspore.common.dtype as mstype
from mindspore.common import ParameterTuple
import mindspore.nn.probability.distribution as msd
import mindspore.ops as ops
import mindspore.nn as nn
import mindspore as ms

from mindspore.nn.optim.optimizer import Optimizer
from mindspore.nn.optim.optimizer import opt_init_args_register
from mindspore.nn.probability.zhusuan.utils import check_type

import numpy as np



class SampleOneLeapFrogStepCell(nn.Cell):
    """
    The Hamiltonian Monte Carlo (HMC) sampler that performs one leapfrog step.
    Currently, the variables to be sampled must be global one.

    Check more details in: https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Args:
        network (Cell): A Cell wrapper for a BayesianNet with construct function. 
            The global variables are set as parameters in the construction and 
            used as stochastic nodes in the BayesianNet.
        n_leapfrogs (Int): Steps for the leapfrog integrator.
        step_size (Float): Learning rate for the leapfrog integrator.

    Inputs:
        inputs: The data used to forward the network.

    """

    def __init__(self, network, n_leapfrogs, step_size=0.25):
        super(SampleOneLeapFrogStepCell, self).__init__()
        self.network = network

        check_type('n_leapfrogs', n_leapfrogs, int)
        check_type('step_size', step_size, float)

        self.n_leapfrogs = n_leapfrogs
        self.step_size = step_size
        self.normal_dist = msd.Normal(0,1,dtype=mstype.float32)
        self.grad = C.GradOperation(get_by_list=True, sens_param=False)
        self.params = ParameterTuple(self.network.trainable_params())
        self.reduce_sum = ops.ReduceSum(keep_dims=False)

    def construct(self, *inputs):

        q0 = [q.copy() for q in self.params]
        p0 = [self.normal_dist('sample', q.shape,) for q in q0]

        q1 = [q.copy() for q in q0]
        p1 = [p.copy() for p in p0]

        grad_f = self.grad(self.network, self.params)
        grads = grad_f(*inputs)
        
        ## leapfrog integrator
        for s in range(self.n_leapfrogs):

            for i,v in enumerate(q1):
                p1[i] = p1[i] - self.step_size * grads[i] / 2.0
                q1[i] = q1[i] + self.step_size * p1[i]

            for i,v in enumerate(self.params):
                v.set_data(q1[i])

            grad_f = self.grad(self.network, self.params)
            grads = grad_f(*inputs)

            for i,v in enumerate(q1):
                p1[i] = p1[i] - self.step_size * grads[i] / 2.0

        ## reverse p1
        for p in p1:
            p = -1 * p

        ## M-H step
        print('start')
        for i,v in enumerate(self.params):
            v.set_data(q0[i])
        log_prob_q0 = self.network.construct(*inputs)
        log_prob_p0 = 0

        for p in p0:
            log_prob_p0 += self.reduce_sum(self.normal_dist('log_prob', p))

        print('end')
        for i,v in enumerate(self.params):
            v.set_data(q1[i])
        log_prob_q1 = self.network.construct(*inputs)
        log_prob_p1 = 0

        for p in p1:
            log_prob_p1 += self.reduce_sum(self.normal_dist('log_prob', p))

        acceptance = log_prob_q1 + log_prob_p1 - log_prob_p0 - log_prob_q0

        print('acceptance change: ', acceptance)
        r = Tensor(np.log(np.random.rand(), dtype='float32'), ms.float32)

        ## undo change
        res = log_prob_q1
        if (acceptance < r):
            print('    reset: r = ', r.asnumpy())
            for i,v in enumerate(self.params):
                v.set_data(q0[i])
            res = log_prob_q0
        else:
            print('    accept: r = ', r.asnumpy())

        return res
