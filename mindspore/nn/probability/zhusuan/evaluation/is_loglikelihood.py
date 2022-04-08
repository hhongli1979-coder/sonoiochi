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
"IS"

from mindspore.nn.probability.zhusuan.variational import ELBO

all__ = [
    'is_loglikelihood',
]


def is_loglikelihood(bn, proposal, observed):
    """
    Marginal log likelihood (:math:`log p(x)`) estimates using self-normalized
    importance sampling. Currently, we use ELBO to relpace the importance sampling
    to get an approximate result.

    Args: 
        bn (BayesianNet): the network describing the generating process of the Bayesian net.
        proposal (BayesianNet): the proposal distribution (network).
        observed (Dict<str,Tensor>: the data sample and observations.

    Returns:
        (Tensor): the loglikelihood.
    """

    model = ELBO(bn, proposal)
    ret = model.construct(observed)

    return ret
