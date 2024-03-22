import shutil

import numpy as np
import pytest
import torch
from mindspore.ops import Dense
from mindspore.ops.composite.base import GradOperation
from torch.nn.functional import linear

import mindspore


class DenseCell(mindspore.nn.Cell):
    def __init__(self):
        super(DenseCell, self).__init__()
        self.dense = Dense()

    def construct(self, x, w, b):
        return self.dense(x, w, b)


dense_cell = DenseCell()


def get_bias_shape(shape_w):
    if len(shape_w) == 2:
        return (shape_w[0],)
    else:
        return ()


@pytest.mark.parametrize("shape_x, shape_w, has_bias", [
    # ((4, 2), (3, 2), False),
    ((4, 2), (3, 2), True),

#     ((4, 4, 2), (3, 2), False),
    ((4, 4, 2), (3, 2), True),

#     ((2,), (3, 2), False),
    ((2,), (3, 2), True),

#     ((2,), (2,), False),
    ((2,), (2,), True),

    # ((4, 2,), (2,), False),
    # ((4, 2,), (2,), True),
])
@pytest.mark.parametrize("mode, dynamic", [
    # [mindspore.PYNATIVE_MODE, 0],
    [mindspore.GRAPH_MODE, 0],
    [mindspore.GRAPH_MODE, 1],
    [mindspore.GRAPH_MODE, 2],
])
def test_dense(mode, dynamic, shape_x, shape_w, has_bias):
    # x @ w^T + b

    # x: (*, in_features)
    # w: (out_features, in_features)
    # b: (out_features,)
    shutil.rmtree('graphs', ignore_errors=True)

    mindspore.context.set_context(mode=mode, save_graphs=2, save_graphs_path='graphs')

    x = random_input(shape_x)
    w = random_input(shape_w)
    b = random_input(get_bias_shape(shape_w)) if has_bias else None

    x_ms = mindspore.tensor(x)
    w_ms = mindspore.tensor(w)
    b_ms = mindspore.tensor(b) if has_bias else None

    x_torch = torch.tensor(x, requires_grad=True)
    w_torch = torch.tensor(w, requires_grad=True)
    b_torch = torch.tensor(b, requires_grad=True) if has_bias else None

    if dynamic == 1:
        x_rank = len(shape_x)
        w_rank = len(shape_w)
        b_rank = len(get_bias_shape(shape_w))

        if b_rank == 0:
            bias = mindspore.tensor(b, dtype=mindspore.float32)
        else:
            bias = mindspore.tensor(shape=[None] * b_rank, dtype=mindspore.float32)

        dense_cell.set_inputs(mindspore.tensor(shape=[None] * x_rank, dtype=mindspore.float32),
                              mindspore.tensor(shape=[None] * w_rank, dtype=mindspore.float32),
                              bias if has_bias else None)
    elif dynamic == 2:
        dense_cell.set_inputs(mindspore.tensor(shape=None, dtype=mindspore.float32),
                              mindspore.tensor(shape=None, dtype=mindspore.float32),
                              mindspore.tensor(shape=None, dtype=mindspore.float32) if has_bias else None)

    expect = linear(x_torch, w_torch, b_torch)
    expect_ms = mindspore.tensor(expect.detach().numpy())
    actual = dense_cell(x_ms, w_ms, b_ms)

    expect_np = expect.detach().numpy()
    actual_np = actual.asnumpy()
    np.testing.assert_allclose(expect_np, actual_np, rtol=1e-4, atol=1e-4)

    expect.backward(expect)

    expect_grad_x = x_torch.grad.numpy()
    expect_grad_w = w_torch.grad.numpy()
    expect_grad_b = b_torch.grad.numpy() if has_bias else None

    dense_cell_grad = GradOperation(get_all=True, sens_param=True)(dense_cell)

    if has_bias:
        actual_grad_x, actual_grad_w, actual_grad_b = dense_cell_grad(x_ms, w_ms, b_ms, expect_ms)
    else:
        actual_grad_x, actual_grad_w = dense_cell_grad(x_ms, w_ms, b_ms, expect_ms)

    np.testing.assert_allclose(expect_grad_x, actual_grad_x.asnumpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(expect_grad_w, actual_grad_w.asnumpy(), rtol=1e-4, atol=1e-4)
    if has_bias:
        np.testing.assert_allclose(expect_grad_b, actual_grad_b.asnumpy(), rtol=1e-4, atol=1e-4)


def random_input(shape):
    return np.array(np.random.randn(*shape), dtype=np.float32)
