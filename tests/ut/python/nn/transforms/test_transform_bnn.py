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
"""test_transform_bnn"""

import numpy as np
import pytest
from mindspore.common.api import _executor
from mindspore.common.tensor import Tensor
import mindspore.nn as nn
from mindspore.nn.probability import transforms, bnn_layers


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.conv = nn.Conv2d(3, 64, 3, has_bias=False, weight_init='normal')
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(64 * 64 * 64, 12)  # padding=0

    def construct(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.flatten(x)
        out = self.fc(x)
        return out


def _get_dense_args(dense):
    return {"in_channels": dense.in_channels, "out_channels": dense.out_channels}


def _get_conv_args(conv):
    return {"in_channels": conv.in_channels, "out_channels": conv.out_channels,
            "pad_mode": conv.pad_mode, "kernel_size": conv.kernel_size,
            "stride": conv.stride, "has_bias": conv.has_bias}


def test_transform_to_bnn_model():
    net = Net()
    criterion = nn.SoftmaxCrossEntropyWithLogits(is_grad=False, sparse=True)
    optim = nn.Momentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
    net_with_loss = nn.WithLossCell(net, criterion)
    train_network = nn.TrainOneStepCell(net_with_loss, optim)

    bnn_transformer = transforms.TransformToBNN(train_network, 60000, 0.1)
    train_bnn_network = bnn_transformer.transform_to_bnn_model()
    train_bnn_network.set_train()

    batch_size = 2
    inputs = Tensor(np.ones([batch_size, 3, 64, 64]).astype(np.float32) * 0.01)
    label = Tensor(np.ones([batch_size]).astype(np.int32))
    _executor.compile(train_bnn_network, inputs, label)


def transform_to_bnn_layer(
        dnn_layer,
        bnn_layer,
        get_args=None,
        add_args=None):
    net = Net()
    criterion = nn.SoftmaxCrossEntropyWithLogits(is_grad=False, sparse=True)
    optim = nn.Momentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
    net_with_loss = nn.WithLossCell(net, criterion)
    train_network = nn.TrainOneStepCell(net_with_loss, optim)

    bnn_transformer = transforms.TransformToBNN(train_network, 60000, 0.1)
    train_bnn_network = bnn_transformer.transform_to_bnn_layer(dnn_layer, bnn_layer, get_args, add_args)
    train_bnn_network.set_train()

    batch_size = 2
    inputs = Tensor(np.ones([batch_size, 3, 64, 64]).astype(np.float32) * 0.01)
    label = Tensor(np.ones([batch_size]).astype(np.int32))
    _executor.compile(train_bnn_network, inputs, label)


def test_dnn_layer_error():
    with pytest.raises(ValueError):
        transform_to_bnn_layer(nn.BatchNorm2d, bnn_layers.DenseReparam)


def test_bnn_layer_error():
    with pytest.raises(ValueError):
        transform_to_bnn_layer(nn.Dense, nn.BatchNorm2d)


def test_layer_add_args():
    add_args = {"has_bias": True}
    transform_to_bnn_layer(nn.Dense, bnn_layers.DenseReparam, _get_dense_args, add_args)


def test_layer_dense():
    transform_to_bnn_layer(nn.Dense, bnn_layers.DenseReparam, _get_dense_args)


def test_layer_conv():
    transform_to_bnn_layer(nn.Conv2d, bnn_layers.ConvReparam, _get_conv_args)
