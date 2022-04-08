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
"""Normal Distribution"""
import numpy as np
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore._checkparam import Validator
from mindspore.common import dtype as mstype
from mindspore.nn.probability.distribution.distribution import Distribution
from mindspore.nn.probability.distribution._utils.utils import check_greater_zero, check_distribution_name
from mindspore.nn.probability.distribution._utils.custom_ops import exp_generic, log_generic


import mindspore
from mindspore import Tensor
import mindspore.nn as NN

from scipy import linalg

class MultivariateNormal(Distribution):
    """
    Multi-variate Normal distribution, where covariance is parameterized with the lower triangular matrix
     :math:`L` in Cholesky decomposition : math:`LL^T = \Sigma`.

    Args:
        mean (Tensor): The mean of the Multi-variate Normal distribution. Default: None.
        cov_tril (Tensor): An (N+1)-D `float` Tensor of shape `[..., n_dim, n_dim]`.
            Each slice `[i, ..., k, :, :]` represents the lower triangular matrix in the Cholesky decomposition of the
             covariance of a single distribution.. Default: None.
        seed (int): The seed used in sampling. The global seed is used if it is None. Default: None.
        dtype (mindspore.dtype): The type of the event samples. Default: mstype.float32.
        name (str): The name of the distribution. Default: 'MultivariateNormal'.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Note:
        `cov_tril` must be greater than zero.
        `dist_spec_args` are `mean` and `cov_tril`.
        `dtype` must be a float type because Normal distributions are continuous.

    """

    def __init__(self,
                 mean=None,
                 cov_tril=None,
                 seed=None,
                 dtype=mstype.float32,
                 name="MultivariateNormal"):
        """
        Constructor of MultivariateNormal distribution.
        """
        param = dict(locals())
        param['param_dict'] = {'mean': mean, 'cov_tril': cov_tril}
        valid_dtype = mstype.float_type
        Validator.check_type_name("dtype", dtype, valid_dtype, type(self).__name__)
        super(MultivariateNormal, self).__init__(seed, dtype, name, param)

        self._mean_value = self._add_parameter(mean, 'mean')
        self._cov_tril_value = self._add_parameter(cov_tril, 'cov_tril')

        # ops needed for the class
        self.exp = exp_generic
        self.expm1 = P.Expm1()
        self.log = log_generic
        self.erf = P.Erf()
        self.squeeze = P.Squeeze(0)
        self.cast = P.Cast()
        self.const = P.ScalarToArray()
        self.shape = P.Shape()
        self.sq = P.Square()
        self.sqrt = P.Sqrt()
        self.matmul = NN.MatMul() #P.MatMul()
        self.reduce_sum = P.ReduceSum()
        self.matrix_diag_part = NN.MatrixDiagPart() #P.DiagPart()
        self.expand_dims = P.ExpandDims()
        self.zeros_like = P.ZerosLike()
        self.ones_like = P.OnesLike()
        self.concat = P.Concat()
        self.tile = P.Tile()
        ## TODO: matrix_triangular_solve is TODO in MindSpore. Here is the issue link:
        #               https://gitee.com/mindspore/mindspore/issues/I48OF8?from=project-issuehttps:
        #               //gitee.com/mindspore/mindspore/issues/I48OF8?from=project-issuehttps:
        #               //gitee.com/mindspore/mindspore/issues/I48OF8?from=project-issue
        self.matrix_triangular_solve = P.math_ops.MatrixTriangularSolve() #TridiagonalSolve()

        # self.choleskytrsm = P.CholeskyTrsm() #P.CusCholeskyTrsm()


    def extend_repr(self):
        if self.is_scalar_batch:
            s = f'mean = {self._mean_value}, cov_tril = {self._cov_tril_value}'
        else:
            s = f'batch_shape = {self._broadcast_shape}'
        return s

    def _get_dist_type(self):
        return "MultivariateNormal"

    def _get_dist_args(self, mean=None, cov_tril=None):
        if mean is not None:
            self.checktensor(mean, 'mean')
        else:
            mean = self._mean_value
        if cov_tril is not None:
            self.checktensor(cov_tril, 'cov_tril')
        else:
            cov_tril = self._cov_tril_value
        return mean, cov_tril

    def _mean(self, mean=None, cov_tril=None):
        """
        The mean of the distribution.
        """
        mean, cov_tril = self._check_param_type(mean, cov_tril)
        return mean

    def _sd(self, mean=None, cov_tril=None):
        """
        The standard deviation of the distribution.
        """
        mean, cov_tril = self._check_param_type(mean, cov_tril)
        return cov_tril

    def _log_prob(self, value, mean=None, cov_tril=None):
        r"""
        Evaluate log probability.

        Args:
            value (Tensor): The value to be evaluated.
            mean (Tensor): The mean of the distribution. Default: self._mean_value.
            cov_tril (Tensor): The standard deviation the distribution. Default: self._sd_value.

        .. math::
            L(x) = -1* \frac{(x - \mu)^2}{2. * \sigma^2} - \log(\sqrt(2* \pi * \sigma^2))
        """
        value = self._check_value(value, 'value')
        value = self.cast(value, self.dtype)
        mean, cov_tril = self._check_param_type(mean, cov_tril)

        log_det = 2 * self.reduce_sum(
            self.log(self.diag_part(cov_tril)), axis=-1)
        n_dim = mean.shape[-1]
        log_z = - n_dim / 2 * self.log(
            2 * Tensor(np.pi, dtype=self.dtype)) - log_det / 2
        # # log_z.shape == batch_shape
        # if self._check_numerics:
        #     log_z = tf.check_numerics(log_z, "log[det(Cov)]")

        # (given-mean)' Sigma^{-1} (given-mean) =
        # (g-m)' L^{-T} L^{-1} (g-m) = |x|^2, where Lx = g-m =: y.
        y = self.expand_dims(value - mean, -1)

        ## TODO: matrix_triangular_solve is TODO in MindSpore. Here is the issue link:
        #               https://gitee.com/mindspore/mindspore/issues/I48OF8?from=project-issuehttps:
        #               //gitee.com/mindspore/mindspore/issues/I48OF8?from=project-issuehttps:
        #               //gitee.com/mindspore/mindspore/issues/I48OF8?from=project-issue
        x = self.matrix_triangular_solve(cov_tril, y, lower=True)
        x = self.squeeze(x, -1)
        stoc_dist = -0.5 * self.reduce_sum(self.sq(x), axis=-1)
        return log_z + stoc_dist

    def _cdf(self, value, mean=None, cov_tril=None):
        r"""
        Evaluate the cumulative distribution function on the given value.

        Args:
            value (Tensor): The value to be evaluated.
            mean (Tensor): The mean of the distribution. Default: self._mean_value.
            cov_tril (Tensor): The standard deviation the distribution. Default: self._sd_value.

        .. math::
            cdf(x) = 0.5 * (1+ Erf((x - \mu) / ( \sigma * \sqrt(2))))
        """
        ## TODO：Check the equations here
        value = self._check_value(value, 'value')
        value = self.cast(value, self.dtype)
        mean, cov_tril = self._check_param_type(mean, cov_tril)
        sqrt2 = self.sqrt(self.const(2.0))
        adjusted = (value - mean) / (cov_tril * sqrt2)
        return 0.5 * (1.0 + self.erf(adjusted))

    def _kl_loss(self, dist, mean_b, cov_tril_b, mean=None, cov_tril=None):
        r"""
        Evaluate MultivariateNormal-MultivariateNormal KL divergence, i.e. KL(a||b).

        Args:
            dist (str): The type of the distributions. Should be "Normal" in this case.
            mean_b (Tensor): The mean of distribution b.
            cov_tril_b (Tensor): The standard deviation distribution b.
            mean_a (Tensor): The mean of distribution a. Default: self._mean_value.
            cov_tril_a (Tensor): The standard deviation distribution a. Default: self._sd_value.

        .. math::
            KL(a||b) = 0.5 * (\frac{MEAN(a)}{STD(b)} - \frac{MEAN(b)}{STD(b)}) ^ 2 +
                       0.5 * EXPM1(2 * (\log(STD(a)) - \log(STD(b))) - (\log(STD(a)) - \log(STD(b)))
        """
        ## TODO：Check the equations here
        check_distribution_name(dist, 'MultivariateNormal')
        mean_b = self._check_value(mean_b, 'mean_b')
        sd_b = self._check_value(cov_tril_b, 'cov_tril_b')
        mean_b = self.cast(mean_b, self.parameter_type)
        sd_b = self.cast(sd_b, self.parameter_type)
        mean_a, sd_a = self._check_param_type(mean, cov_tril)
        diff_log_scale = self.log(sd_a) - self.log(sd_b)
        squared_diff = self.sq(mean_a / sd_b - mean_b / sd_b)
        return 0.5 * squared_diff + 0.5 * self.expm1(2 * diff_log_scale) - diff_log_scale

    def _sample(self, shape=(), mean=None, cov_tril=None):
        """
        Sampling.

        Args:
            shape (tuple): The shape of the sample. Default: ().
            mean (Tensor): The mean of the samples. Default: self._mean_value.
            cov_tril (Tensor): An (N+1)-D `float` Tensor of shape `[..., n_dim, n_dim]`.
                Each slice `[i, ..., k, :, :]` represents the lower triangular matrix in the Cholesky decomposition
                of the covariance of a single distribution.. Default: None.

        Returns:
            Tensor, with the shape being shape + batch_shape.
        """
        shape = self.checktuple(shape, 'shape')
        mean, cov_tril = self._check_param_type(mean, cov_tril)
        batch_shape = self.shape(mean + cov_tril)
        origin_shape = shape + batch_shape
        if origin_shape == ():
            sample_shape = (1,)
        else:
            sample_shape = origin_shape

        n_samples = Tensor([shape[-1]])
        def tile(t):
            new_shape = self.concat((n_samples, self.ones_like(Tensor(self.shape(t)))))
            return self.tile(self.expand_dims(t, 0), tuple(new_shape.asnumpy().tolist()))

        batch_mean = tile(mean)
        batch_cov = tile(cov_tril)
        batch_mean = self.expand_dims(batch_mean, -1)
        batch_cov = self.expand_dims(batch_cov, -1)

        # sample_norm = C.normal(sample_shape, mean, cov_tril, self.seed)
        # noise = C.normal(sample_shape, self.zeros_like(mean), self.ones_like(mean), self.seed)
        noise =  C.normal(self.shape(batch_mean), self.cast(self.const(0.0), mindspore.float32),
                         self.cast(self.const(1.0), mindspore.float32), self.seed)

        print([batch_mean.shape, batch_cov.shape, noise.shape, batch_shape])
        sample_norm = self.matmul(batch_cov, noise) + batch_mean

        value = self.cast(sample_norm, self.dtype)
        if origin_shape == ():
            value = self.squeeze(value)
        return value
