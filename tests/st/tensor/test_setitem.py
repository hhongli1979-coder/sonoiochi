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
import copy

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, ops


class NetIndexBool(nn.Cell):
    def construct(self, x):
        x[True] *= 3
        return x


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_setitem_index_bool(mode):
    """
    Feature: tensor setitem
    Description: Verify the result of tensor setitem with indexes are bool
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = NetIndexBool()
    x = Tensor(np.arange(6 * 7 * 8 * 9).reshape((6, 7, 8, 9)).astype(np.float32))
    x = net(Tensor(x))
    x_np = np.arange(6 * 7 * 8 * 9).reshape((6, 7, 8, 9)).astype(np.float32)
    x_np[True] *= 3
    assert np.allclose(x_np, x.asnumpy())


class NetIndexNone(nn.Cell):
    def construct(self, x):
        x[None] *= 3
        return x


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_setitem_index_none(mode):
    """
    Feature: tensor setitem
    Description: Verify the result of tensor setitem with indexes are None
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = NetIndexBool()
    x = Tensor(np.arange(6 * 7 * 8 * 9).reshape((6, 7, 8, 9)).astype(np.float32))
    x = net(x)
    x_np = np.arange(6 * 7 * 8 * 9).reshape((6, 7, 8, 9)).astype(np.float32)
    x_np[None] *= 3
    assert np.allclose(x_np, x.asnumpy())


def do_copy(x):
    if isinstance(x, Tensor):
        return x.copy()
    return copy.deepcopy(x)

def tensor_setitem_func(x):
    y0, y1, y2, y3, y4, y5, y6, y7, y8, y9 = do_copy(x), do_copy(x), do_copy(x), do_copy(x), do_copy(x), do_copy(x), \
                                             do_copy(x), do_copy(x), do_copy(x), do_copy(x)
    y0[0] = -1
    y1[0:2] = -1
    y2[True] = -1
    y3[False] = -1
    y4[None] = -1
    y5[...] = -1
    y6[0, 0:2, True] = -1
    y7[0:2, None, ...] = -1
    y8[[0, 1]] = -1
    y9[[0, 1]] = -1.0
    return y0, y1, y2, y3, y4, y5, y6, y7, y8, y9


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE,])
def test_setitem_refactor(mode):
    """
    Feature: tensor setitem
    Description: Verify the result of tensor setitem with refactor codes
    Expectation: success
    """
    ms.set_context(mode=mode)
    os.environ["TENSOR_INDEX_REFACTOR"] = "1"
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    # basic index
    np_y = tensor_setitem_func(np_x)
    ms_y = tensor_setitem_func(ms_x)
    for i in range(len(np_y)):
        assert np.allclose(
            np_y[i], ms_y[i].asnumpy()), f"idx:{i}, np_y:{np_y[i]} {np_y[i].shape}, ms_y:{ms_y[i]} {ms_y[i].shape}"
    # tensor index
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    np_x[0] = -1
    ms_x[Tensor(0)] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    np_x[True] = -1
    ms_x[Tensor(True)] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    np_x[False] = -1
    ms_x[Tensor(False)] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    np_x[0:2] = -1
    ms_x[Tensor(0):Tensor(2)] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    np_x[[0, 1]] = -1
    ms_x[Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    # tuple index
    np_x = np.array([[[-1, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
                     [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, None, ...]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    # fancy index
    np_x = np.array([[[-1, -1, -1, -1], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [-1, -1, -1, -1], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, -1, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], 0, [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), Tensor(0), Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [4, -1, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[0, [0, 1], [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor(0), Tensor([0, 1]), Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [-1, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, -1, 14, 15], [16, -1, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], 0:2, [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), 0:2, Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, -1, -1, -1], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [-1, -1, -1, -1], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], True, [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), Tensor(True), Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, -1, -1, -1], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [-1, -1, -1, -1], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], None, [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), None, Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [-1, 5, 6, 7], [-1, 9, 10, 11]],
                     [[12, -1, 14, 15], [16, -1, 18, 19], [20, -1, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], ..., [0, 1]] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), ..., Tensor([0, 1])] = -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    del os.environ["TENSOR_INDEX_REFACTOR"]

def tensor_setitem_with_add_func(x):
    y0, y1, y2, y3, y4, y5, y6, y7, y8 = do_copy(x), do_copy(x), do_copy(x), do_copy(x), do_copy(x), do_copy(x), \
                                         do_copy(x), do_copy(x), do_copy(x)
    y0[0] += -1
    y1[0:2] += -1
    y2[True] += -1
    y3[False] += -1
    y4[None] += -1
    y5[...] += -1
    y6[0, 0:2, True] += -1
    y7[0:2, None, ...] += -1
    y8[[0, 1]] += -1
    return y0, y1, y2, y3, y4, y5, y6, y7, y8


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE,])
def test_setitem_with_add_refactor(mode):
    """
    Feature: tensor setitem
    Description: Verify the result of tensor setitem with add with refactor codes
    Expectation: success
    """
    ms.set_context(mode=mode)
    os.environ["TENSOR_INDEX_REFACTOR"] = "1"
    np_x = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    np_y = tensor_setitem_with_add_func(np_x)
    ms_y = tensor_setitem_with_add_func(ms_x)
    for i in range(len(np_y)):
        assert np.allclose(
            np_y[i], ms_y[i].asnumpy()), f"idx:{i}, np_y:{np_y[i]} {np_y[i].shape}, ms_y:{ms_y[i]} {ms_y[i].shape}"

    # tuple index
    np_x = np.array([[[-1, 0, 1, 2], [3, 4, 5, 6], [7, 8, 9, 10]],
                     [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, None, ...]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    # fancy index
    np_x = np.array([[[-1, 0, 1, 2], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [15, 16, 17, 18], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 12, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], 0, [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), Tensor(0), Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [4, 4, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[0, [0, 1], [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor(0), Tensor([0, 1]), Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [3, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 12, 14, 15], [16, 16, 18, 19], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], 0:2, [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), 0:2, Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 0, 1, 2], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [15, 16, 17, 18], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], True, [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), Tensor(True), Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 0, 1, 2], [4, 5, 6, 7], [8, 9, 10, 11]],
                     [[12, 13, 14, 15], [15, 16, 17, 18], [20, 21, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], None, [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), None, Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    np_x = np.array([[[-1, 1, 2, 3], [3, 5, 6, 7], [7, 9, 10, 11]],
                     [[12, 12, 14, 15], [16, 16, 18, 19], [20, 20, 22, 23]]])
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[[0, 1], ..., [0, 1]] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"
    ms_x = Tensor(np.arange(2 * 3 * 4).reshape(2, 3, 4))
    ms_x[Tensor([0, 1]), ..., Tensor([0, 1])] += -1
    assert np.allclose(np_x, ms_x.asnumpy()), f"np_x:{np_x} {np_x.shape}, ms_x:{ms_x} {ms_x.shape}"

    del os.environ["TENSOR_INDEX_REFACTOR"]


class Net_setitem_index_grad1(nn.Cell):
    def construct(self, x, i):
        x = ops.abs(x)
        # basic index
        if i == 0:
            x[True] *= 3
        if i == 1:
            x[None] *= 3
        return x


pt_y0 = [[[0., 3., 3., 3.,],
          [3., 3., 3., 3.,],
          [3., 3., 3., 3.,]],
         [[3., 3., 3., 3.,],
          [3., 3., 3., 3.,],
          [3., 3., 3., 3.,]]]
pt_y0_np = np.array(pt_y0)

pt_y1 = [[[0., 3., 3., 3.,],
          [3., 3., 3., 3.,],
          [3., 3., 3., 3.,]],
         [[3., 3., 3., 3.,],
          [3., 3., 3., 3.,],
          [3., 3., 3., 3.,]]]
pt_y1_np = np.array(pt_y1)

pt_result1 = [pt_y0_np, pt_y1_np]


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE,])
def test_setitem_refactor_grad1(mode):
    """
    Feature: tensor setitem
    Description: Verify the result of tensor setitem grad1 with refactor codes
    Expectation: success
    """
    ms.set_context(mode=mode)
    os.environ["TENSOR_INDEX_REFACTOR"] = "1"

    k = 2
    for i in range(k):
        x_np = np.arange(2 * 3 * 4).reshape((2, 3, 4)).astype(np.float32)

        net = Net_setitem_index_grad1()
        net.set_inputs()
        ms_grad_func = ms.grad(net)

        ms_x = Tensor(x_np)
        ms_grad = ms_grad_func(ms_x, i)

        assert np.allclose(pt_result1[i], ms_grad.asnumpy(
        )), f"i:{i}, pt_x.grad:{pt_result1[i]} {pt_result1[i].shape}, ms_grad:{ms_grad} {ms_grad.shape}"

    del os.environ["TENSOR_INDEX_REFACTOR"]
