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
from ..distribution.normal import Normal
from ...cell import Cell
from ...loss.loss import MSELoss


class ELBO(Cell):
    """
    The Evidence Lower Bound (ELBO).
    Variational inference minimizes the Kullback-Leibler (KL) divergence from the variational distribution to
    the posterior distribution. It maximizes the evidence lower bound (ELBO), a lower bound on the logarithm of
    the marginal probability of the observations log p(x). The ELBO is equal to the negative KL divergence up to
    an additive constant.

    Args:
        latent_size(int): The size of the latent space. Default: 20.
        latent_prior(str): The prior distribution of latent space. Default: Normal.
            - Normal: The prior distribution of latent space is Normal.
        output_dis(str): The distribution of output data.
            - Normal: If the distribution of output data is Normal, the reconstruct loss is MSELoss.
            - Bernoulli: If the distribution of output data is Bernoulli, the reconstruct loss is BinaryCrossEntropy.
    """

    def __init__(self, latent_size=None, latent_prior='Normal', output_dis='Normal'):
        super(ELBO, self).__init__()
        self.exp = P.Exp()
        self.sum = P.ReduceSum()
        self.flatten = P.Flatten()
        if latent_prior == 'Normal':
            self.q = Normal()
            self.p = Normal([0]*latent_size, [1]*latent_size)
        if output_dis == 'Normal':
            self.recon_loss = MSELoss(reduction='sum')
        elif output_dis == 'Bernoulli':
            self.recon_loss = P.BinaryCrossEntropy(reduction='sum')

    def construct(self, data, label):
        recon_x, x, mu, std, z = data
        x = self.flatten(x)
        recon_x = self.flatten(recon_x)
        re_loss = self.recon_loss(x, recon_x)
        kl_loss = -(self.p('log_prob', z) - self.q('log_prob', z, mu, std)) * self.q('prob', z, mu, std)
        elbo = re_loss + self.sum(kl_loss)
        return elbo
