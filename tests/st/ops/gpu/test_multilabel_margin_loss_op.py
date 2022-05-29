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
from mindspore.ops import operations as P


class Net(nn.Cell):
    def __init__(self, reduction):
        super(Net, self).__init__()
        self.loss = P.MultilabelMarginLoss(reduction=reduction)

    def construct(self, x, target):
        return self.loss(x, target)


def multilabel_margin_loss_template(nptype_input, reduction):
    multilabel_margin_loss_net = Net(reduction)

    pt_dic = {
        0: [
            [[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.4, 0.8]],
            [[2, 1, -1, 1], [3, 0, -1, 1]],
        ],
        1: [
            [0.1, 0.2, 0.3, 0.4],
            [2, 1, -1, 1],
        ]
    }

    answer_dic = {
        0: {
            'none': [1, 0.85], 'sum': [1.85], 'mean': [0.925],
            'tar': [[False, True, True, False], [True, False, False, True]],
        },
        1: {
            'none': [1], 'sum': [1], 'mean': [1],
            'tar': [False, True, True, False],
        }
    }

    for idx in range(2):
        predict = Tensor(np.array(pt_dic.get(idx)[0]).astype(nptype_input))
        target = Tensor(np.array(pt_dic.get(idx)[1]).astype(np.int64))
        loss, is_target = multilabel_margin_loss_net(predict, target)
        loss_np = loss.asnumpy()
        expected_loss = np.array(
            answer_dic[idx][reduction]).astype(nptype_input)
        expected_tar = Tensor(answer_dic[idx]['tar'])

        if nptype_input == np.float64:
            ertol_loss = 1e-05
        elif nptype_input == np.float32:
            ertol_loss = 1e-04
        elif nptype_input == np.float16:
            ertol_loss = 1e-03

        np.testing.assert_allclose(loss_np, expected_loss, ertol_loss)
        assert loss_np.dtype == expected_loss.dtype
        assert is_target.dtype == expected_tar.dtype
        assert is_target.all() == expected_tar.all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multilabel_margin_loss_no_reduction():
    """
    Feature: reduction = none
    Description: all dtype of input with the reduction = none
    Expectation: success
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    multilabel_margin_loss_template(np.float32, "none")
    multilabel_margin_loss_template(np.float16, "none")
    multilabel_margin_loss_template(np.float64, "none")


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multilabel_margin_loss_mean_reduction():
    """
    Feature: reduction = mean
    Description: all dtype of input with the reduction = mean
    Expectation: success
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    multilabel_margin_loss_template(np.float32, "mean")
    multilabel_margin_loss_template(np.float16, "mean")
    multilabel_margin_loss_template(np.float64, "mean")


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multilabel_margin_loss_sum_reduction():
    """
    Feature: reduction = sum
    Description: all dtype of input with the reduction = sum
    Expectation: success
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    multilabel_margin_loss_template(np.float32, "sum")
    multilabel_margin_loss_template(np.float16, "sum")
    multilabel_margin_loss_template(np.float64, "sum")
