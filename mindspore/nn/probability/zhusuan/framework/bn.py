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
""" Bayesian Network """

import mindspore.nn as nn

import mindspore.nn.probability.distribution as msd
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P


class BayesianNet(nn.Cell):
    """
        Each network in Zhusuan is a BayesianNet, which consists of a set of 'stochastic nodes'.
        Since the current mindspore version does not support storage in __init__(), the nodes
        must be set as input in related functions.
    """

    def __init__(self):
        super().__init__()
        self.normal_dist = msd.Normal(dtype=mstype.float32)
        self.bernoulli_dist = msd.Bernoulli(dtype=mstype.float32)
        self.fill = P.Fill()
        self.reduce_sum = P.ReduceSum(keep_dims=True)
        self.support_non_tensor_inputs = True

    def bernoulli(self, name, probs, sample_shape, observed, nodes):
        """ Bernoulli distribution wrapper """

        if name in observed:
            node = observed[name]
        else:
            node = self.bernoulli_dist('sample', sample_shape, probs)
        logprob = self.reduce_sum(self.bernoulli_dist('log_prob', node, probs), 1)
        nodes[name] = (node, logprob)
        return nodes, nodes.keys()

    def normal(self, name, mean, sd, sample_shape, observed, nodes, reparameterize=True):
        """ Normal distribution wrapper """

        if name in observed:
            node = observed[name]
        else:
            if reparameterize:
                ones = self.fill(mstype.float32, sample_shape, 1.)
                zeros = self.fill(mstype.float32, sample_shape, 0.)
                epsilon = self.normal_dist('sample', sample_shape, zeros, ones)
                node = epsilon * sd + mean
            else:
                node = self.normal_dist('sample', sample_shape, mean, sd)

        logprob = self.reduce_sum(self.normal_dist('log_prob', node, mean, sd), 1)
        nodes[name] = (node, logprob)
        return nodes, nodes.keys()

    def construct(self, observed):
        """
        Currently the BayesianNet supports any number of variables, which are storaged
        in the `nodes` dict.
        Args:
            observed: Dict type. The data sample, observation.
        """
        raise NotImplementedError
