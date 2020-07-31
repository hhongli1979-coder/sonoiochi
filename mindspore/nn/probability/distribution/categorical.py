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
"""Categorical Distribution"""
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype
from .distribution import Distribution
from ._utils.utils import logits_to_probs, probs_to_logits, check_probs_or_logits


class Categorical(Distribution):
    """
    Creates a categorical distribution parameterized by either probs or logits (but not both).

    Args:
        probs (Tensor): event probabilities.
        logits (Tensor): event log-odds.
        seed (int): seed to use in sampling. Default: 0.

    Note:
        probs must be non-negative, finite and have a non-zero sum, and it will be normalized to sum to 1.

    Examples:
        >>>    probs = [0.25, 0.25, 0.25, 0.25]
        >>>    n = nn.Categorical(probs=probs, dtype=mstype.float32)
    """
    def __init__(self,
                 probs=None,
                 logits=None,
                 seed=0,
                 dtype=mstype.float32,
                 name="Categorical"):
        if (probs is None) == (logits is None):
            raise ValueError("Either 'prob' or 'logits' must be specified, but not both.")
        self.reduce_sum = P.ReduceSum(keep_dims=True)
        self.log = P.Log()
        self.exp = P.Exp()
        self.shape = P.Shape()
        self.reshape = P.Reshape()
        self.div = P.RealDiv()
        self.size = P.Size()
        if probs is not None:
            check_probs_or_logits(probs, "probs")
            input_sum = self.reduce_sum(probs, -1)
            self.probs = self.div(probs, input_sum)
            self.logits = self._logits()
            self._param = self.probs
        else:
            check_probs_or_logits(logits, "logits")
            input_sum = self.reduce_sum(self.exp(logits), -1)
            self.logits = logits - self.log(input_sum)
            self.probs = self._probs()
            self._param = self.logits
        self._num_events = self.shape(self._param)[-1]
        param = dict(locals())
        super(Categorical, self).__init__(dtype, name, param)
        self.mutinomial = P.Multinomial(seed=seed)
        self.cast = P.Cast()
        self.expandim = P.ExpandDims()
        self.squeeze = P.Squeeze(-1)
        self.gather = P.GatherV2()
        self.cunsum = P.CumSum()

    def _logits(self):
        return probs_to_logits(self.probs)

    def _probs(self):
        return logits_to_probs(self.logits)

    def _sample(self, name, sample_shape=()):
        """
        Sampling.

        Args:
            name (str): name of the function. Should always be 'sample' when passed in from construct.
            sample_shape (tuple): shape of the sample. Default: ().

        Returns:
            Tensor, shape is shape(probs)[:-1] + sample_shape
        """
        if name == 'sample':
            if isinstance(sample_shape, int):
                sample_shape = tuple((sample_shape,))
            if not isinstance(sample_shape, tuple):
                raise ValueError("sample shape must be a int or tuple")
            num_sample = 1
            for i in sample_shape:
                num_sample *= i
            probs_2d = self.reshape(self.probs, (-1, self._num_events))
            samples = self.mutinomial(self.cunsum(probs_2d, -1), num_sample)
            extend_shape = sample_shape
            if len(self.shape(self.probs)) > 1:
                extend_shape = self.shape(self.probs)[:-1] + sample_shape
            return self.reshape(samples, extend_shape)
        return None

    def _broad_cast_shape(self, a, b):
        """
        Broadcast Tensor shape.

        Args:
            a (Tensor): A Tensor need to Broadcast.
            b (Tensor): Another Tensor need to Broadcast.

        Returns:
            Tuple, Broadcast shape.
        """
        shape_a = self.shape(a)
        shape_b = self.shape(b)
        size_a = len(shape_a)
        size_b = len(shape_b)
        if size_a > size_b:
            size = size_a
            shape_out = shape_a
            shape_short = shape_b
            diff_size = size_a - size_b
        else:
            size = size_b
            shape_out = shape_b
            shape_short = shape_a
            diff_size = size_b - size_a
        for i in range(diff_size, size):
            if shape_out[i] == shape_short[i - diff_size]:
                continue
            if shape_out[i] == 1 or shape_short[i - diff_size] == 1:
                shape_out[i] = shape_out[i] * shape_b[i - diff_size]
            else:
                raise ValueError(f"Shape {shape_a} and {shape_b} is not broadcastable.")
        return shape_out

    def _log_prob(self, name, value):
        r"""
        Evaluate log probability.

        Args:
            name (str): name of the funtion passed in from construct.
            value (Tensor): value to be evaluated.
        """
        if name in self._prob_functions and value is not None:
            value = self.expandim(self.cast(value, self._dtype), -1)
            broad_shape = self._broad_cast_shape(value, self._param)
            broad = P.BroadcastTo(broad_shape)
            value = broad(value)
            log_pmf = broad[..., :1]
            return self.squeeze(self.gather(log_pmf, value, -1))
        return None

    def _entropy(self, name):
        r"""
       Evaluate entropy.

       .. math::
           H(X) = -\sum(logits * probs)
       """
        if name == "entropy":
            p_log_p = self.logits * self.probs
            return self.reduce_sum(-p_log_p, -1)
        return None
