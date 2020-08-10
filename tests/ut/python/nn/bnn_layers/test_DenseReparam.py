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
""" test DenseReparam """

import numpy as np
import pytest
from mindspore.common.api import _executor
from mindspore.common.tensor import Tensor
import mindspore.nn as nn
from mindspore.nn.probability import bnn_layers
from mindspore.nn.probability.bnn_layers import layer_distribution as layer_dist


def test_dense_channels_error():
    with pytest.raises(ValueError):
        bnn_layers.DenseReparam(3, 0)

    with pytest.raises(ValueError):
        bnn_layers.DenseReparam(-1, 2)


class Net(nn.Cell):
    def __init__(self,
                 input_channels,
                 output_channels,
                 has_bias=True,
                 activation='relu',
                 weight_prior_fn=layer_dist.NormalPrior(),
                 weight_posterior_fn=lambda name, shape: layer_dist.NormalPosterior(name=name, shape=shape),
                 bias_prior_fn=layer_dist.NormalPrior(),
                 bias_posterior_fn=lambda name, shape: layer_dist.NormalPosterior(name=name, shape=shape)
                 ):
        super(Net, self).__init__()
        self.fc = bnn_layers.DenseReparam(input_channels,
                                          output_channels,
                                          has_bias=has_bias,
                                          activation=activation,
                                          weight_prior_fn=weight_prior_fn,
                                          weight_posterior_fn=weight_posterior_fn,
                                          bias_prior_fn=bias_prior_fn,
                                          bias_posterior_fn=bias_posterior_fn)

    def construct(self, x):
        x = self.fc(x)
        return x


def test_compile_has_bias():
    """ test_compile_has_bias """
    net = Net(64, 8)
    input_data = Tensor(np.random.randint(0, 255, [128, 64]).astype(np.float32))
    _executor.compile(net, input_data)

    # training
    net_train = Net(64, 8)
    net_train.set_train()
    _executor.compile(net_train, input_data)


def test_compile_no_bias():
    """ test_compile_no_bias """
    net = Net(64, 8, has_bias=False)
    input_data = Tensor(np.random.randint(0, 255, [128, 64]).astype(np.float32))
    _executor.compile(net, input_data)

    # training
    net_train = Net(64, 8, has_bias=False)
    net_train.set_train()
    _executor.compile(net_train, input_data)


def test_compile_prior():
    """ test_compile_prior"""
    net = Net(64, 8,
              weight_prior_fn=layer_dist.NormalPrior(mean=1),
              bias_prior_fn=layer_dist.NormalPrior(std=0.1))
    input_data = Tensor(np.random.randint(0, 255, [128, 64]).astype(np.float32))
    _executor.compile(net, input_data)

    # training
    net_train = Net(64, 8, has_bias=False)
    net_train.set_train()
    _executor.compile(net_train, input_data)


def test_compile_posterior():
    """ test_compile_posterior"""
    net = Net(64, 8,
              weight_posterior_fn=lambda shape, name: layer_dist.NormalPosterior(name=name, shape=shape, loc_mean=0.1,
                                                                                 untransformed_scale_mean=-3),
              bias_posterior_fn=lambda shape, name: layer_dist.NormalPosterior(name=name, shape=shape, loc_mean=0.1,
                                                                               untransformed_scale_mean=-3))
    input_data = Tensor(np.random.randint(0, 255, [128, 64]).astype(np.float32))
    _executor.compile(net, input_data)

    # training
    net_train = Net(64, 8, has_bias=False)
    net_train.set_train()
    _executor.compile(net_train, input_data)
