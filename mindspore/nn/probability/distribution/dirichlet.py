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

class Dirichlet(Distribution):
    """
    Dirichlet distribution

    Args:
        alpha (Tensor):A N-D (N >= 1) `float` Tensor of shape (..., n_categories).
            Each slice `[i, j, ..., k, :]` represents the concentration parameter
            of a Dirichlet distribution. Should be positive.
        seed (int): The seed used in sampling. The global seed is used if it is None. Default: None.
        dtype (mindspore.dtype): The type of the event samples. Default: mstype.float32.
        name (str): The name of the distribution. Default: 'Dirichlet'.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Note:
        `alpha` must be greater than zero.
        `dist_spec_args` are `alpha`.
        `dtype` must be a float type.

    """

    def __init__(self,
                 alpha=None,
                 seed=None,
                 dtype=mstype.float32,
                 name="Dirichlet"):
        """
        Constructor of Dirichlet distribution.
        """
        param = dict(locals())
        param['param_dict'] = {'alpha': alpha}
        valid_dtype = mstype.float_type
        Validator.check_type_name("dtype", dtype, valid_dtype, type(self).__name__)
        super(Dirichlet, self).__init__(seed, dtype, name, param)

        self._alpha = self._add_parameter(alpha, 'alpha')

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
        self.digamma = NN.DiGamma()
        self.lbeta = NN.LBeta()


    def extend_repr(self):
        if self.is_scalar_batch:
            s = f'alpha = {self._alpha}'
        else:
            s = f'batch_shape = {self._broadcast_shape}'
        return s

    def _get_dist_type(self):
        return "Dirichlet"

    def _get_dist_args(self, alpha=None):
        if alpha is not None:
            self.checktensor(alpha, 'alpha')
        else:
            alpha = self._alpha
        return alpha

    def _log_prob(self, value, alpha=None):
        r"""
        Evaluate log probability.

        Args:
            value (Tensor): The value to be evaluated.
            alpha (Tensor): the concentration parameter of a Dirichlet distribution. Should be positive.

        """
        value = self._check_value(value, 'value')
        value = self.cast(value, self.dtype)
        alpha = self._check_param_type(alpha)
        lbeta_alpha = self.lbeta(alpha)
        log_given = self.log(value)
        log_p = -lbeta_alpha + self.reduce_sum((alpha - 1) * log_given, -1)
        return log_p

    def _sample(self, shape=(), alpha=None):
        """
        Sampling.

        Args:
            shape (tuple): The shape of the sample. Default: ().
            alpha (Tensor): the concentration parameter of a Dirichlet distribution. Should be positive.

        Returns:
            Tensor, with the shape being shape + batch_shape.
        """
        shape = self.checktuple(shape, 'shape')
        alpha = self._check_param_type(alpha)
        batch_shape = self.shape(alpha)
        origin_shape = shape + batch_shape
        if origin_shape == ():
            sample_shape = (1,)
        else:
            sample_shape = origin_shape

        n_samples = Tensor([shape[-1]])
        # def tile(t):
        #     new_shape = self.concat((n_samples, self.ones_like(Tensor(self.shape(t)))))
        #     return self.tile(self.expand_dims(t, 0), tuple(new_shape.asnumpy().tolist()))

        ones = self.fill(self.dtype, sample_shape, 1.0)
        samples = C.gamma(sample_shape, alpha=self.alpha, beta=ones, seed=self.seed)
        return samples / self.reduce_sum(samples, -1, keep_dims=True)


