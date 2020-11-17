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
# ==============================================================================
import numpy as np
import mindspore as ms
import mindspore.ops.operations as P
import mindspore.nn.probability.distribution as msd
from mindspore.nn import Cell
from mindspore import context, Tensor
from mindspore.common.parameter import Parameter
from mindspore import dtype

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


# https://gitee.com/mindspore/mindspore/issues/I24GPL?from=project-issue
class Sampling(Cell):
    """
    Test class: sample of Normal distribution.
    """
    def __init__(self, shape, seed=0):
        super(Sampling, self).__init__()
        self.n1 = msd.Normal(0, 1, seed=seed, dtype=dtype.float32)
        self.shape = shape

    def construct(self, mean=None, sd=None):
        s1 =  self.n1.sample(self.shape, mean, sd)
        s2 =  self.n1.sample(self.shape, mean, sd)
        s3 =  self.n1.sample(self.shape, mean, sd)
        return s1, s2, s3


def test_sample_graph():
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    shape = (2, 3)
    seed = 0
    samp = Sampling(shape, seed=seed)
    sample1,sample2,sample3 = samp()
    '''
    Multiple calls of the same function will be optimized as one call during complication.
    However, the function has random values calculated, and the results should be different.
    '''
    print("first sample is :", sample1)
    print("second sample is:", sample2)
    print("third sample is:", sample3)
    assert ((sample1 != sample2).any() and (sample1 != sample3).any() and (sample2 != sample3).any()), \
        "The results should be different!"


class StandardNormalNet(Cell):
    def __init__(self, shape, seed=0, seed2=0):
        super(StandardNormalNet, self).__init__()
        self.shape = shape
        self.seed = seed
        self.seed2 = seed2
        self.standard_normal = P.StandardNormal(seed, seed2)

    def construct(self):
        s1 = self.standard_normal(self.shape)
        s2 = self.standard_normal(self.shape)
        s3 = self.standard_normal(self.shape)
        return s1, s2, s3


def test_standard_normal():
    shape = (4, 16)
    net = StandardNormalNet(shape)
    s1, s2, s3 = net()
    assert ((s1 != s2).any() and (s1 != s3).any() and (s2 != s3).any()), \
        "The results should be different!"


class StandardLaplaceNet(Cell):
    def __init__(self, shape, seed=0, seed2=0):
        super(StandardLaplaceNet, self).__init__()
        self.shape = shape
        self.seed = seed
        self.seed2 = seed2
        self.standard_laplace = P.StandardLaplace(seed, seed2)

    def construct(self):
        s1 = self.standard_laplace(self.shape)
        s2 = self.standard_laplace(self.shape)
        s3 = self.standard_laplace(self.shape)
        return s1, s2, s3


def test_standard_laplace():
    shape = (4, 16)
    net = StandardLaplaceNet(shape)
    s1, s2, s3 = net()
    assert ((s1 != s2).any() and (s1 != s3).any() and (s2 != s3).any()), \
        "The results should be different!"


class GammaNet(Cell):
    def __init__(self, shape, alpha, beta, seed=0, seed2=0):
        super(GammaNet, self).__init__()
        self.shape = shape
        self.alpha = alpha
        self.beta = beta
        self.seed = seed
        self.seed2 = seed2
        self.gamma = P.Gamma(seed, seed2)

    def construct(self):
        s1 = self.gamma(self.shape, self.alpha, self.beta)
        s2 = self.gamma(self.shape, self.alpha, self.beta)
        s3 = self.gamma(self.shape, self.alpha, self.beta)
        return s1, s2, s3


def test_gamma():
    shape = (4, 16)
    alpha = Tensor(1.0, ms.float32)
    beta = Tensor(1.0, ms.float32)
    net = GammaNet(shape, alpha, beta)
    s1, s2, s3 = net()
    assert ((s1 != s2).any() and (s1 != s3).any() and (s2 != s3).any()), \
        "The results should be different!"


class PoissonNet(Cell):
    def __init__(self, shape, seed=0, seed2=0):
        super(PoissonNet, self).__init__()
        self.shape = shape
        self.seed = seed
        self.seed2 = seed2
        self.poisson = P.Poisson(seed, seed2)

    def construct(self, mean):
        s1 = self.poisson(self.shape, mean)
        s2 = self.poisson(self.shape, mean)
        s3 = self.poisson(self.shape, mean)
        return s1, s2, s3


def test_poisson():
    shape = (4, 16)
    mean = Tensor(5.0, ms.float32)
    net = PoissonNet(shape=shape)
    s1, s2, s3 = net(mean)
    assert ((s1 != s2).any() and (s1 != s3).any() and (s2 != s3).any()), \
        "The results should be different!"


class UniformIntNet(Cell):
    def __init__(self, shape, seed=0, seed2=0):
        super(UniformIntNet, self).__init__()
        self.shape = shape
        self.seed = seed
        self.seed2 = seed2
        self.uniform_int = P.UniformInt(seed, seed2)

    def construct(self, minval, maxval):
        s1 = self.uniform_int(self.shape, minval, maxval)
        s2 = self.uniform_int(self.shape, minval, maxval)
        s3 = self.uniform_int(self.shape, minval, maxval)
        return s1, s2, s3


def test_uniform_int():
    shape = (4, 16)
    minval = Tensor(1, ms.int32)
    maxval = Tensor(5, ms.int32)
    net = UniformIntNet(shape)
    s1, s2, s3 = net(minval, maxval)
    assert ((s1 != s2).any() and (s1 != s3).any() and (s2 != s3).any()), \
        "The results should be different!"


class UniformRealNet(Cell):
    def __init__(self, shape, seed=0, seed2=0):
        super(UniformRealNet, self).__init__()
        self.shape = shape
        self.seed = seed
        self.seed2 = seed2
        self.uniform_real = P.UniformReal(seed, seed2)

    def construct(self):
        s1 = self.uniform_real(self.shape)
        s2 = self.uniform_real(self.shape)
        s3 = self.uniform_real(self.shape)
        return s1, s2, s3


def test_uniform_real():
    shape = (4, 16)
    net = UniformRealNet(shape)
    s1, s2, s3 = net()
    assert ((s1 != s2).any() and (s1 != s3).any() and (s2 != s3).any()), \
        "The results should be different!"
