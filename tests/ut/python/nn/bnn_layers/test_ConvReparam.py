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
""" test conv """
from __future__ import absolute_import

import numpy as np
import pytest
import mindspore.context as context
import mindspore.nn as nn
from mindspore.nn.probability import bnn_layers
from mindspore.nn.probability.bnn_layers import layer_distribution as layer_dist
from mindspore import Tensor

context.set_context(mode=context.GRAPH_MODE, device_target='GPU')

weight = Tensor(np.ones([2, 2]))
in_channels = 3
out_channels = 64


class Net(nn.Cell):
    """ Net definition """

    def __init__(self,
                 cin,
                 cout,
                 kernel_size,
                 stride=1,
                 pad_mode="valid",
                 padding=0,
                 dilation=1,
                 group=1,
                 has_bias=True,
                 weight_prior_fn=layer_dist.NormalPrior(),
                 weight_posterior_fn=lambda name, shape: layer_dist.NormalPosterior(name=name, shape=shape),
                 bias_prior_fn=layer_dist.NormalPrior(),
                 bias_posterior_fn=lambda name, shape: layer_dist.NormalPosterior(name=name, shape=shape)):
        super(Net, self).__init__()
        self.conv = bnn_layers.ConvReparam(cin,
                                           cout,
                                           kernel_size,
                                           stride,
                                           pad_mode,
                                           padding,
                                           dilation,
                                           group,
                                           has_bias,
                                           weight_prior_fn=weight_prior_fn,
                                           weight_posterior_fn=weight_posterior_fn,
                                           bias_prior_fn=bias_prior_fn,
                                           bias_posterior_fn=bias_posterior_fn)

    def construct(self, input_x):
        return self.conv(input_x)


def test_compile():
    net = Net(3, 64, 3)
    input_data = Tensor(np.random.randint(0, 1, [1, 3, 16, 50]).astype(np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)


def test_compile_nobias():
    net = Net(3, 64, 4, has_bias=False)
    input_data = Tensor(np.ones([1, 3, 16, 50], dtype=np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)


def test_compile_nobias2():
    net = Net(3, 64, (3, 5), has_bias=False)
    input_data = Tensor(np.ones([1, 3, 16, 50], dtype=np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)


def test_compile_pad_same():
    net = Net(3, 64, (3, 5), pad_mode="same", padding=0, has_bias=False)
    input_data = Tensor(np.ones([1, 3, 16, 50], dtype=np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)


def test_compile_pad_valid():
    net = Net(3, 64, (3, 5), pad_mode="valid", padding=0, has_bias=False)
    input_data = Tensor(np.ones([1, 3, 16, 50], dtype=np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)


def test_conv_group_error():
    with pytest.raises(ValueError):
        nn.Conv2d(6, 8, 3, group=3)
    with pytest.raises(ValueError):
        nn.Conv2d(6, 9, 3, group=2)


def test_compile_pad_pad():
    net = Net(3, 64, (3, 5), pad_mode="pad", padding=1, has_bias=False)
    input_data = Tensor(np.ones([1, 3, 16, 50], dtype=np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)


def test_conv_check():
    """ test_conv_check """
    with pytest.raises(ValueError):
        Net(3, 64, 4, pad_mode='sane')

    with pytest.raises(ValueError):
        Net(3, 0, 4)

    with pytest.raises(ValueError):
        Net(3, 1, 4, group=-1)

    with pytest.raises(ValueError):
        Net(3, 1, 4, dilation=-1)

    with pytest.raises(ValueError):
        Net(3, 1, kernel_size=-1)

    with pytest.raises(ValueError):
        Net(3, 1, 4, stride=0)

    with pytest.raises(ValueError):
        Net(0, 1, 4)


def test_compile_fn():
    net = Net(3, 64, 3,
              weight_prior_fn=layer_dist.NormalPrior(std=0.2),
              weight_posterior_fn=lambda name, shape: layer_dist.NormalPosterior(name=name, shape=shape, loc_mean=0.1,
                                                                                 untransformed_scale_mean=-3),
              bias_prior_fn=layer_dist.NormalPrior(),
              bias_posterior_fn=lambda name, shape: layer_dist.NormalPosterior(name=name, shape=shape, loc_std=0.3))
    input_data = Tensor(np.ones([1, 3, 16, 50], np.float32))
    ans = net(input_data)
    assert isinstance(ans, Tensor)
