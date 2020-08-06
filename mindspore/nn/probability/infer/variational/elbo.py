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
"""The Evidence Lower Bound (ELBO)."""
from mindspore.ops import operations as P
from mindspore._checkparam import check_int_positive
from ..distribution.normal import Normal
from ...cell import Cell
from ...loss.loss import MSELoss


class ELBO(Cell):
    r"""
    The Evidence Lower Bound (ELBO).

    Variational inference minimizes the Kullback-Leibler (KL) divergence from the variational distribution to
    the posterior distribution. It maximizes the evidence lower bound (ELBO), a lower bound on the logarithm of
    the marginal probability of the observations log p(x). The ELBO is equal to the negative KL divergence up to
    an additive constant.
    see more details in `Variational Inference: A Review for Statisticians<https://arxiv.org/abs/1601.00670>`_.

    Args:
        latent_prior(str): The prior distribution of latent space. Default: Normal.
            - Normal: The prior distribution of latent space is Normal.
        output_dis(str): The distribution of output data. Default: Normal.
            - Normal: If the distribution of output data is Normal, the reconstruct loss is MSELoss.
            - Bernoulli: If the distribution of output data is Bernoulli, the reconstruct loss is BinaryCrossEntropy.

    Inputs:
        - **input_data** (Tuple) - (recon_x(Tensor), x(Tensor), mu(Tensor), std(Tensor), z(Tensor), prior(Cell)).
        - **target_data** (Tensor) - the target tensor.

    Outputs:
        Tensor, loss float tensor.
    """

    def __init__(self, latent_prior='Normal', output_dis='Normal'):
        super(ELBO, self).__init__()
        self.sum = P.ReduceSum()
        if latent_prior == 'Normal':
            self.posterior = Normal()
        if output_dis == 'Normal':
            self.recon_loss = MSELoss(reduction='sum')
        elif output_dis == 'Bernoulli':
            self.recon_loss = P.BinaryCrossEntropy(reduction='sum')

    def construct(self, data, label):
        recon_x, x, mu, std, z, prior = data
        re_loss = self.recon_loss(x, recon_x)
        kl_loss = -(prior('log_prob', z) - self.posterior('log_prob', z, mu, std)) \
                  * self.posterior('prob', z, mu, std)
        elbo = re_loss + self.sum(kl_loss)
        return elbo
