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
"""LogNormal Distribution"""
import numpy as np
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype
from mindspore.context import get_context
import mindspore.nn.probability.bijector as msb
import mindspore.nn.probability.distribution as msd
from ._utils.utils import convert_to_batch, check_greater_equal_zero

class LogNormal(msd.TransformedDistribution):
    """
    LogNormal distribution.

    Args:
        mean (int, float, list, numpy.ndarray, Tensor, Parameter): mean of the LogNormal distribution.
        sd (int, float, list, numpy.ndarray, Tensor, Parameter): stddev of the LogNormal distribution.
        seed (int): seed to use in sampling. Default: 0.
        dtype (mindspore.dtype): type of the distribution. Default: mstype.float32.
        name (str): name of the distribution. Default: LogNormal.

    Note:
        Standard deviation should be greater than zero.
        Dist_spec_args are mean and sd.

    Examples:
        >>> # To initialize a LogNormal distribution of mean 3.0 and standard deviation 4.0
        >>> n = msd.LogNormal(3.0, 4.0, dtype=mstype.float32)
        >>>
        >>> # The following creates two independent LogNormal distributions
        >>> n = msd.LogNormal([3.0, 3.0], [4.0, 4.0], dtype=mstype.float32)
        >>>
        >>> # A LogNormal distribution can be initilize without arguments
        >>> # In this case, mean and sd must be passed in through construct.
        >>> n = msd.LogNormal(dtype=mstype.float32)
        >>>
        >>> # To use LogNormal in a network
        >>> class net(Cell):
        >>>     def __init__(self):
        >>>         super(net, self).__init__():
        >>>         self.n1 = msd.LogNormal(0.0, 1.0, dtype=mstype.float32)
        >>>         self.n2 = msd.LogNormal(dtype=mstype.float32)
        >>>
        >>>     # The following calls are valid in construct
        >>>     def construct(self, value, mean_b, sd_b, mean_a, sd_a):
        >>>
        >>>         # Similar calls can be made to other probability functions
        >>>         # by replacing 'prob' with the name of the function
        >>>         ans = self.n1.prob(value)
        >>>         # Evaluate with the respect to distribution b
        >>>         ans = self.n1.prob(value, mean_b, sd_b)
        >>>
        >>>         # mean and sd must be passed in through construct
        >>>         ans = self.n2.prob(value, mean_a, sd_a)
        >>>
        >>>         # Functions 'sd', 'var', 'entropy' have the same usage with 'mean'
        >>>         # Will return [0.0]
        >>>         ans = self.n1.mean()
        >>>         # Will return mean_b
        >>>         ans = self.n1.mean(mean_b, sd_b)
        >>>
        >>>         # mean and sd must be passed in through construct
        >>>         ans = self.n2.mean(mean_a, sd_a)
        >>>
        >>>         # Usage of 'kl_loss' and 'cross_entropy' are similar
        >>>         ans = self.n1.kl_loss('LogNormal', mean_b, sd_b)
        >>>         ans = self.n1.kl_loss('LogNormal', mean_b, sd_b, mean_a, sd_a)
        >>>
        >>>         # Additional mean and sd must be passed in through construct
        >>>         ans = self.n2.kl_loss('LogNormal', mean_b, sd_b, mean_a, sd_a)
        >>>
        >>>         # Sample Usage
        >>>         ans = self.n1.sample()
        >>>         ans = self.n1.sample((2,3))
        >>>         ans = self.n1.sample((2,3), mean_b, sd_b)
        >>>         ans = self.n2.sample((2,3), mean_a, sd_a)
    """

    def __init__(self,
                 mean=None,
                 sd=None,
                 seed=0,
                 dtype=mstype.float32,
                 name="LogNormal"):
        """
        Constructor of LogNormal distribution.
        """
        super(LogNormal, self).__init__(distribution=msd.Normal(mean, sd, dtype=dtype),
                                        bijector=msb.PowerTransform(),
                                        dtype=dtype, name=name)

        #ops needed for the class
        self.const = P.ScalarToArray()
        self.erf = P.Erf()
        self.exp = P.Exp()
        self.expm1 = self._expm1_by_step
        self.fill = P.Fill()
        self.log = P.Log()
        self.shape = P.Shape()
        self.sq = P.Square()
        self.sqrt = P.Sqrt()
        self.zeroslike = P.ZerosLike()

    def extend_repr(self):
        if self.is_scalar_batch:
            str_info = f'mean = {self._mean_value}, standard deviation = {self._sd_value}'
        else:
            str_info = f'batch_shape = {self._broadcast_shape}'
        return str_info

    def _expm1_by_step(self, x):
        """
        Expm1 ops under GPU context.
        """
        return self.exp(x) - 1.0

    def _mean(self, mean=None, sd=None):
        """
        Mean of the distribution.
        """
        mean = self.distribution("mean") if mean is None else mean
        var = self.distribution("var") if sd is None else sd * sd
        return self.exp(mean + 0.5 * var)

    def _mode(self, mean=None, sd=None):
        """
        Mode of the distribution.
        """
        mean = self.distribution("mean") if mean is None else mean
        var = self.distribution("var") if sd is None else sd * sd
        return self.exp(mean - var)

    def _var(self, mean=None, sd=None):
        """
        Varience of the distribution.
        """
        mean = self.distribution("mean") if mean is None else mean
        var = self.distribution("var") if sd is None else sd * sd
        return self.expm1(var) * self.exp(2 * mean + var)

    def _entropy(self, mean=None, sd=None):
        r"""
        Evaluate entropy.

        .. math::
            H(X) = μ + 0.5 + \log(σ) + 0.5 * \log(2pi)
        """
        mean = self.distribution("mean") if mean is None else mean
        sd = self.distribution("sd") if sd is None else sd
        return mean + 0.5 + self.log(sd) + 0.5 * self.log(2 * np.pi)

    def _kl_loss(self, dist, mean_b, sd_b, mean_a=None, sd_a=None):
        r"""
        Evaluate LogNormal-LogNormal kl divergence, i.e. KL(a||b).

        Args:
            dist (str): type of the distributions. Should be "LogNormal" in this case.
            mean_b (Tensor): mean of distribution b.
            sd_b (Tensor): standard deviation distribution b.
            mean_a (Tensor): mean of distribution a. Default: self._mean_value.
            sd_a (Tensor): standard deviation distribution a. Default: self._sd_value.

        .. math::
            KL(a||b) = 0.5 * (\fract{MEAN(a)}{STD(b)} - \fract{MEAN(b)}{STD(b)}) ^ 2 +
                       0.5 * EXPM1(2 * (\log(STD(a)) - \log(STD(b))) - (\log(STD(a)) - \log(STD(b)))
        """
        if dist == 'LogNormal':
            return self.distribution("kl_loss", 'Normal', mean_b, sd_b, mean_a, sd_a)
        return None
