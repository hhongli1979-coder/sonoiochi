# Copyright 2022 Huawei Technologies Co., Ltd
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

import numpy as np
import pytest
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
import mindspore.ops.operations.nn_ops as ops
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype
import torch


class NetTripletMarginLoss(nn.Cell):

    def __init__(self, p=2, swap=False, eps=1e-6, reduction="mean"):
        super(NetTripletMarginLoss, self).__init__()
        self.triplet_margin_loss = ops.TripletMarginLoss(
            p=p, swap=swap, eps=eps, reduction=reduction)

    def construct(self, anchor, positive, negative, margin):
        return self.triplet_margin_loss(anchor, positive, negative, margin)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_float64():
    """
    Feature: Input type of float64
    Description: Input type of [float64, float64, float64, float32].
    Expectation: success.
    """
    for mode in [context.PYNATIVE_MODE, context.GRAPH_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        data_type = np.float64
        anchor_array = np.array([[1.3, 20.5, 5.6]]).astype(data_type)
        positive_array = np.array([[2., 10., 1.],
                                   [6., 7., 10.],
                                   [13., 4., 1.],
                                   [0.33, -4, -1.5]]).astype(data_type)
        negative_array = np.array([[2., 21., 6.],
                                   [68., 9., 10.],
                                   [131., 25., 16.],
                                   [0.31, -0.14, -16.]]).astype(data_type)
        margin = np.float32(2.0)
        p = 0
        swap = True
        reduction = "none"
        eps = 1e-5

        anchor = Tensor(anchor_array)
        positive = Tensor(positive_array)
        negative = Tensor(negative_array)
        mind_margin = Tensor(margin)
        triplet_margin_loss = NetTripletMarginLoss(p=p, swap=swap, reduction=reduction, eps=eps)
        output_ms = triplet_margin_loss(anchor, positive, negative, mind_margin)
        print(output_ms)
        torch_anchor = torch.tensor(anchor_array)
        torch_positive = torch.tensor(positive_array)
        torch_negative = torch.tensor(negative_array)
        torch_loss = torch.nn.TripletMarginLoss(margin=margin, p=p, swap=swap, reduction=reduction, eps=eps)
        expect = torch_loss(torch_anchor, torch_positive, torch_negative)
        assert np.allclose(output_ms.asnumpy(),
                           expect.numpy(),
                           rtol=1e-4,
                           atol=1e-4,
                           equal_nan=False)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_triplet_margin_loss_float32():
    """
    Feature: Input type of float32
    Description: Input type of [float32, float32, float32, float32].
    Expectation: success.
    """
    for mode in [context.GRAPH_MODE, context.PYNATIVE_MODE]:
        context.set_context(mode=mode, device_target="GPU")
        data_type = np.float32
        anchor_array = np.array([[1.3, 20.5, 5.6],
                                 [3.5, 4.8, 7.2],
                                 [0.2, 0.01, 1],
                                 [4, 4.1, 20]]).astype(data_type)
        positive_array = np.array([[2., 10., 1.],
                                   [6., 7., 10.],
                                   [13., 4., 1.],
                                   [0.33, -4, -1.5]]).astype(data_type)
        negative_array = np.array([[2., 21., 6.],
                                   [68., 9., 10.],
                                   [131., 25., 16.],
                                   [0.31, -0.14, -16.]]).astype(data_type)
        margin = 2.0
        p = 1
        swap = False
        reduction = "none"
        eps = 1e-6

        anchor = Tensor(anchor_array)
        positive = Tensor(positive_array)
        negative = Tensor(negative_array)
        mind_margin = Tensor(margin)
        triplet_margin_loss = NetTripletMarginLoss(p=p, swap=swap, reduction=reduction, eps=eps)
        output_ms = triplet_margin_loss(anchor, positive, negative, mind_margin)
        torch_anchor = torch.tensor(anchor_array)
        torch_positive = torch.tensor(positive_array)
        torch_negative = torch.tensor(negative_array)
        torch_loss = torch.nn.TripletMarginLoss(margin=margin, p=p, swap=swap, reduction=reduction, eps=eps)
        expect = torch_loss(torch_anchor, torch_positive, torch_negative)
        assert np.allclose(output_ms.asnumpy(),
                           expect.numpy(),
                           rtol=1e-4,
                           atol=1e-4,
                           equal_nan=False)


class TripletMarginLossFuncNet(nn.Cell):
    def construct(self, anchor, positive, negative, margin):
        return F.triplet_margin_loss(anchor, positive, negative, margin)


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_triplet_margin_loss_functional_api_modes(mode):
    """
    Feature: Test triplet_margin_loss functional api.
    Description: Test triplet_margin_loss functional api for Graph and PyNative modes.
    Expectation: The result triplet_margin_loss to the expect value.
    """
    context.set_context(mode=mode, device_target="GPU")
    anchor = Tensor([[0.3, 0.7], [0.5, 0.5]], mstype.float32)
    positive = Tensor([[0.4, 0.6], [0.4, 0.6]], mstype.float32)
    negative = Tensor([[0.2, 0.9], [0.3, 0.7]], mstype.float32)
    margin = 1.0
    net = TripletMarginLossFuncNet()
    output = net(anchor, positive, negative, margin)
    expected = np.array([0.8881968], np.float32)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected, decimal=4)
