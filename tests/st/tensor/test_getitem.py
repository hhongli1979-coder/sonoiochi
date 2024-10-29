# Copyright 2024 Huawei Technologies Co., Ltd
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
import os
import pytest
from tests.mark_utils import arg_mark

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor


class Net_index3(nn.Cell):
    def construct(self, x, index1, index2, index3):
        y = x[index1, index2, index3]
        return y


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_getitem_index_negative(mode):
    """
    Feature: tensor getitem
    Description: Verify the result of tensor getitem with indexes are negative
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net_index3()
    x_np = np.arange(6 * 7 * 8 * 9).reshape((6, 7, 8, 9)).astype(np.float32)
    index1_np = -1
    index2_np = -1
    index3_np = -1
    y_np = x_np[index1_np, index2_np, index3_np]
    y = net(Tensor(x_np), Tensor(index1_np), Tensor(index2_np), Tensor(index3_np))
    assert np.allclose(y_np, y.asnumpy())


class Net_index2_slice(nn.Cell):
    def construct(self, x, index1, index2):
        y = x[index1, 0:2, index2]
        return y


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_getitem_index_negative_with_slice(mode):
    """
    Feature: tensor getitem
    Description: Verify the result of tensor getitem with indexes are negative
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net_index2_slice()
    x_np = np.arange(6 * 7 * 8 * 9).reshape((6, 7, 8, 9)).astype(np.float32)
    index1_np = -1
    index2_np = -1
    y_np = x_np[index1_np, 0:2, index2_np]
    y = net(Tensor(x_np), Tensor(index1_np), Tensor(index2_np))
    assert np.allclose(y_np, y.asnumpy())


def tensor_getitem_func(x):
    y0 = x[0]
    y1 = x[0:2]
    y2 = x[True]
    y3 = x[False]
    y4 = x[None]
    y5 = x[...]
    y6 = x[0:2, None, ...]
    y7 = x[[0, 1]]
    return y0, y1, y2, y3, y4, y5, y6, y7


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE,])
def test_getitem_refactor(mode):
    """
    Feature: tensor getitem
    Description: Verify the result of tensor getitem with refactor codes
    Expectation: success
    """
    ms.set_context(mode=mode)
    os.environ["TENSOR_INDEX_REFACTOR"] = "1"
    np_x = np.arange(2*3*4).reshape(2, 3, 4)
    ms_x = Tensor(np_x)
    # basic index
    np_y = tensor_getitem_func(np_x)
    ms_y = tensor_getitem_func(ms_x)
    for i in range(len(np_y)):
        assert np.allclose(
            np_y[i], ms_y[i].asnumpy()), f"idx:{i}, np_y:{np_y[i]} {np_y[i].shape}, ms_y:{ms_y[i]} {ms_y[i].shape}"
    # tensor index
    np_y = np_x[0]
    ms_y = ms_x[Tensor(0)]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    np_y = np_x[True]
    ms_y = ms_x[Tensor(True)]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    np_y = np_x[False]
    ms_y = ms_x[Tensor(False)]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    np_y = np_x[0:2]
    ms_y = ms_x[Tensor(0):Tensor(2)]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    np_y = np_x[[0, 1]]
    ms_y = ms_x[Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    # tuple index
    np_y = np.array([[[0, 1, 2, 3]], [[4, 5, 6, 7]]])
    ms_y = ms_x[0, 0:2, True]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    np_y = np.array([[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]])
    ms_y = ms_x[[0, None, ...]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    # fancy index
    np_y = np.array([[0, 1, 2, 3], [16, 17, 18, 19]])
    ms_y = ms_x[[0, 1], [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor([0, 1]), Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    np_y = np.array([0, 13])
    ms_y = ms_x[[0, 1], 0, [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor([0, 1]), Tensor(0), Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    np_y = np.array([0, 5])
    ms_y = ms_x[0, [0, 1], [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor(0), Tensor([0, 1]), Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    np_y = np.array([[0, 4], [13, 17]])
    ms_y = ms_x[[0, 1], 0:2, [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor([0, 1]), 0:2, Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    np_y = np.array([[0, 1, 2, 3], [16, 17, 18, 19]])
    ms_y = ms_x[[0, 1], True, [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor([0, 1]), Tensor(True), Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    np_y = np.array([[[0, 1, 2, 3]], [[16, 17, 18, 19]]])
    ms_y = ms_x[[0, 1], None, [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor([0, 1]), None, Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    np_y = np.array([[0, 4, 8], [13, 17, 21]])
    ms_y = ms_x[[0, 1], ..., [0, 1]]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"
    ms_y = ms_x[Tensor([0, 1]), ..., Tensor([0, 1])]
    assert np.allclose(np_y, ms_y.asnumpy()), f"y:{np_y} {np_y.shape}, ms_y:{ms_y} {ms_y.shape}"

    del os.environ["TENSOR_INDEX_REFACTOR"]


def tensor_getitem_func_cpp(x):
    y0 = x[0]
    y1 = x[0:2]
    y2 = x[True]
    y3 = x[False]
    y4 = x[None]
    y5 = x[...]
    y6 = x[0:2, None, ...]
    y7 = x[[0, 1]]
    return y0, y1, y2, y3, y4, y5, y6, y7


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE,])
def test_getitem_refactor_cpp(mode):
    """
    Feature: tensor getitem
    Description: Verify the result of tensor getitem with refactor codes
    Expectation: success
    """
    ms.set_context(mode=mode)
    os.environ["TENSOR_INDEX_REFACTOR"] = "2"
    np_x = np.arange(2*3*4).reshape(2, 3, 4)
    ms_x = Tensor(np_x)
    # basic index
    np_y = tensor_getitem_func_cpp(np_x)
    ms_y = tensor_getitem_func_cpp(ms_x)
    for i in range(len(np_y)):
        assert np.allclose(
            np_y[i], ms_y[i].asnumpy()), f"idx:{i}, np_y:{np_y[i]} {np_y[i].shape}, ms_y:{ms_y[i]} {ms_y[i].shape}"
    # tensor index
    del os.environ["TENSOR_INDEX_REFACTOR"]