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
"""GumbelSoftmax Distribution"""
import numpy as np
from mindspore.ops import operations as P
from mindspore._checkparam import Validator
from mindspore.common import dtype as mstype
import mindspore.nn as nn
import mindspore.nn.probability.bijector as msb
import mindspore.nn.probability.distribution as msd
from mindspore.nn.probability.distribution.transformed_distribution import TransformedDistribution
from mindspore.nn.probability.distribution._utils.utils import check_distribution_name, check_prob
from mindspore.nn.probability.distribution._utils.custom_ops import exp_generic, log_generic

import mindspore
from mindspore import Tensor

class GumbelSoftmax(TransformedDistribution):
    """
    Gumbel Softmax distribution.

    Args:
        temperature (Tensor): A 0-D `float` Tensor. The temperature of the relaxed distribution. The temperature should be positive.
        porbs (Tensor): A N-D (N >= 1) `float` Tensor of shape (..., n_categories). Each slice `[i, j, ..., k, :]` represents
            the un-normalized log probabilities for all categories.
                .. math:: \\mathrm{logits} \\propto \\log p
        seed (int): the seed used in sampling. The global seed is used if it is None. Default: None.
        dtype (mindspore.dtype): type of the distribution. Default: mstype.float32.
        name (str): the name of the distribution. Default: 'GumbelSoftmax'.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Note:
        `porbs` must be less than 1.0（not included）and larger than 0.0（included）.
        `dist_spec_args` are `temperature` and `porbs`.
        `dtype` must be a float type because Gumbel distributions are continuous.

    Examples:
        >>> import mindspore
        >>> import mindspore.nn as nn
        >>> import mindspore.nn.probability.distribution as msd
        >>> from mindspore import Tensor
        >>> class Prob(nn.Cell):
        ...     def __init__(self):
        ...         super(Prob, self).__init__()
        ...             temperature = Tensor(np.array(1.0), dtype=mindspore.float32)
        ...             logits = Tensor(np.ones([3, 2])-.001, dtype=mindspore.float32)
        ...             self.gum_softmax =  = msd.GumbelSoftmax(logits, temperature, dtype=mindspore.float32)
        ...
        ...     def construct(self, x_):
        ...         return self.gum_softmax.prob(x_)
        >>> value = np.array([1.0, 2.0]).astype(np.float32)
        >>> pdf = Prob()
        >>> output = pdf(Tensor(value, dtype=mindspore.float32))
    """

    def __init__(self,
                 probs=None,
                 temperature=None,
                 seed=0,
                 dtype=mstype.float32,
                 name="GumbelSoftmax"):
        """
        Constructor of GumbelSoftmax distribution.
        """
        valid_dtype = mstype.float_type
        Validator.check_type_name("dtype", dtype, valid_dtype, type(self).__name__)
        gumbel_cdf = msb.GumbelCDF(0.0, 1.0)
        super(GumbelSoftmax, self).__init__(
            distribution=msd.Uniform(0.0, 1.0, dtype=dtype),
            bijector=msb.Invert(gumbel_cdf),
            seed=seed, name=name)

        # overwrite default_parameters and parameter_names
        self._reset_parameters()
        # self._loc = self._add_parameter(loc, 'loc')
        # self._scale = self._add_parameter(scale, 'scale')
        self._probs = self._add_parameter(probs, 'probs')
        if self._probs is not None:
            check_prob(self.probs)
        self._temperature = self._add_parameter(temperature, 'temperature')
        self._gumbel_bijector = gumbel_cdf

        # ops needed for the class
        self.cast = P.Cast()
        self.const = P.ScalarToArray()
        self.exp = exp_generic
        self.expm1 = P.Expm1()
        self.fill = P.Fill()
        self.lgamma = nn.LGamma()
        self.log = log_generic
        self.shape = P.Shape()
        self.squeeze = P.Squeeze(0)
        self.sqrt = P.Sqrt()
        self.softmax = P.Softmax()
        self.reduce_sum = P.ReduceSum()

    @property
    def probs(self):
        """
        Return the un-normalized log probabilities for all categories of Concrete (GumbelSoftmax) Distribution.
        """
        return self._probs

    @property
    def temperature(self):
        """
        Return the temperature of Concrete.
        """
        return self._temperature

    def extend_repr(self):
        if self.is_scalar_batch:
            str_info = f'probs = {self.probs}, temperature = {self.temperature}'
        else:
            str_info = f'batch_shape = {self._broadcast_shape}'
        return str_info

    def _get_dist_type(self):
        return "GumbelSoftmax"

    def _get_dist_args(self, probs1=None, temperature=None):
        if probs1 is not None:
            self.checktensor(probs1, 'probs')
        else:
            probs1 = self.probs
        if temperature is not None:
            self.checktensor(temperature, 'temperature')
        else:
            temperature = self.temperature

        return probs1, temperature

    def _log_prob(self, value):
        """
        Logarithm probability of given value.
        """
        probs, temperature = self.probs, self.temperature
        value = self._check_value(value, 'value')
        value = self.cast(value, self.dtype)
        log_given = self.log(value)
        log_temperature = self.log(temperature)

        n = Tensor(probs.shape[-1], dtype=mindspore.float32)
        temp = probs - temperature * log_given
        return self.lgamma(n) + (n - 1) * log_temperature + \
            self.reduce_sum(temp - log_given, axis=-1) - \
            n * self.log(self.reduce_sum(self.exp(temp), axis=-1))

    def _sample(self, shape=()):
        shape = self.checktuple(shape, 'shape')
        origin_shape = shape + self._broadcast_shape
        if origin_shape == ():
            sample_shape = (1,)
        else:
            sample_shape = origin_shape

        probs, temperature = self.probs, self.temperature

        org_sample = self.distribution("sample", sample_shape) # Uniform Dist
        org_sample = self.cast(org_sample, self.dtype)
        gumbel = self.bijector("forward", org_sample)  # Gumbel Value
        # gumbel = -self.log(-self.log(org_sample)) # Another way to get gumbel

        value = self.softmax((probs + gumbel) / temperature)

        if origin_shape == ():
            value = self.squeeze(value)
        return value
