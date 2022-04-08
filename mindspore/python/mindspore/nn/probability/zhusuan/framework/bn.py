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
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops.primitive import constexpr
from mindspore.nn.probability.zhusuan.utils import check_type


class BayesianNet(nn.Cell):
    """
    Each network in Zhusuan is a BayesianNet, which consists of a set of 'stochastic nodes'.
    Since the current mindspore version does not support storage in __init__(), the nodes
    must be set as input in related functions.

    Supported Platforms:
        ``GPU``
    """

    def __init__(self):
        super().__init__()
        self.normal_dist = msd.Normal(dtype=mstype.float32)
        self.bernoulli_dist = msd.Bernoulli(dtype=mstype.float32)
        self.fill = P.Fill()
        self.reduce_sum = P.ReduceSum(keep_dims=True)
        self.reduce_mean = P.ReduceMean(keep_dims=True)
        self.support_non_tensor_inputs = True

    def bernoulli(self, name, probs, sample_shape, observed, nodes, reduce_sum=None, reduce_mean=None):
        """ 
        Bernoulli distribution wrappered stochastic node.

        Args:
            name (str): The name of stochastic node. 
            probs (Tensor): The probability of that the outcome is 1.
            sample_shape (tuple): The shape of the sample. 
            observed (Dict<str,Tensor>): The data sample, observation. When the keys of observation 
                contains the name, the stochastic node will return the observation instead of sampling.
            nodes (Dict<str, <Tensor, Tensor>>): The stochastic nodes in context. Each node consists 
                of two tensors, where the first one is its sample value, and the second one is its likelihood.

        Returns:
            (Dict<str, <Tensor, Tensor>>, str[]): Nodes and keys.The current stochastic node will be added 
                into the nodes.

        Raises:
            TypeError: If type(name) not equals to str
        """

        check_type('name', name, str)

        if name in observed:
            node = observed[name]
        else:
            node = self.bernoulli_dist('sample', sample_shape, probs)

        logprob = self.bernoulli_dist('log_prob', node, probs)
        
        if not reduce_sum is None:
            logprob = self.reduce_sum(logprob, reduce_sum)

        if not reduce_mean is None:
            logprob = self.reduce_mean(logprob, reduce_mean)


        nodes[name] = (node, logprob)
        return nodes, nodes.keys()

    def normal(self, name, mean, sd, sample_shape, observed, nodes, \
            reparameterize=True, reduce_sum=None, reduce_mean=None):
        """ 
        Normal distribution wrappered stochastic node.

        Args:
            name (str): The name of stochastic node. 
            mean (Tensor): The mean of the Normal distribution.
            sd (Tensor): The standard deviation of the Normal distribution.
            sample_shape (tuple): The shape of the sample. 
            observed (Dict<str,Tensor>): The data sample, observation. When the keys of observation 
                contains the name, the stochastic node will return the observation instead of sampling.
            nodes (Dict<str, <Tensor, Tensor>>): The stochastic nodes in context. Each node consists 
                of two tensors, where the first one is its sample value, and the second one is its likelihood.
            reparameterize (bool): Whether to use the reparameterization trick. Default: True

        Returns:
            (Dict<str, <Tensor, Tensor>>, str[]): Nodes and keys.The current stochastic node will be added 
                into the nodes.

        Raises:
            TypeError: If type(name) not equals to str
        """

        check_type('name', name, str)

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

        logprob = self.normal_dist('log_prob', node, mean, sd)
        if not reduce_sum is None:
            logprob = self.reduce_sum(logprob,reduce_sum)

        if not reduce_mean is None:
            logprob = self.reduce_mean(logprob,reduce_mean)

        nodes[name] = (node, logprob)
        return nodes, nodes.keys()

    def construct(self, observed):
        """
        Currently the BayesianNet supports any number of variables, which are storaged
        in the `nodes` dict.

        Args:
            observed (Dict<str,Tensor>): The data sample and observations. The related stochastic nodes 
                will replace the sampling process with the pre-determined observations.

        Returns:
            (Dict<str, <Tensor, Tensor>>, str[]): Stochastic nodes and keys constructed in the net flow.
        """
        raise NotImplementedError
