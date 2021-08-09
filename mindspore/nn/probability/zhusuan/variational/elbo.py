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
""" ELBO """

import mindspore.nn as nn

from mindspore.ops import operations as P
from mindspore.nn.probablity.zhusuan.framework import BayesianNet


class ELBO(nn.Cell):
    """ 
    The Evidence Lower Bound (ELBO) class.

    Maximizing the ELBO wrt. variational parameters is equivalent to minimizing KL(q,p), i.e.,
    the KL-divergence between the variational posterior (q) and the true posterior (p).

    Args:
        generator (BayesianNet): the generator network.
        variational (BayesianNet): the variational network.

    Inputs:
        observed (Dict<str,Tensor>): The data sample and observations. The related stochastic nodes
            will replace the sampling process with the pre-determined observations.
        reduce_mean (bool): whether to reduce the final results to get a scalar. Default: True.

    Outputs:
        (Tensor): The ELBO value wrapped with Tensor class.

    Raises:
        TypeError: if generator is not an instance of BayesianNet.
        TypeError: if variational is not an instance of BayesianNet.

    """

    def __init__(self, generator, variational):
        super().__init__()

        if not isinstance(generator, BayesianNet):
            raise TypeError("the generator should be an instance of BayesianNet")
        if not isinstance(variational, BayesianNet):
            raise TypeError("the variational should be an instance of BayesianNet")

        self.generator = generator
        self.variational = variational
        self.reduce_mean = P.ReduceMean(keep_dims=False)
        self.support_non_tensor_inputs = True

    def log_joint(self, nodes):
<<<<<<< HEAD
=======
        """
           compute the log joint likelihood of the samples in give stochastic nodes.

           Args:
               nodes (Dict<str, <Tensor, Tensor>): stochastic nodes.

           Returns:
               (Tensor): the log joint likelihood.
        """
>>>>>>> 7a159aea044a82ebc23544ceac6f29918f54a7d5
        log_joint_ = 0.
        for node in nodes.keys():
            _, logp = nodes[node]
            if logp is not None:
                log_joint_ += logp
        return log_joint_

    def construct(self, observed, reduce_mean=True):
        nodes_q, _ = self.variational(observed)
<<<<<<< HEAD

        g_observed = {}
        for v_name in nodes_q.keys():
            g_observed[v_name] = nodes_q[v_name][0]
        for x_name in observed.keys():
            g_observed[x_name] = observed[x_name]

=======

        g_observed = {}
        for v_name in nodes_q.keys():
            g_observed[v_name] = nodes_q[v_name][0]
        for x_name in observed.keys():
            g_observed[x_name] = observed[x_name]

>>>>>>> 7a159aea044a82ebc23544ceac6f29918f54a7d5
        nodes_p, _ = self.generator(g_observed)

        logpxz = self.log_joint(nodes_p)
        logqz = self.log_joint(nodes_q)

        if logqz.shape and reduce_mean:
            elbo = self.reduce_mean(logpxz - logqz)
        else:
            elbo = logpxz - logqz

        return -elbo
