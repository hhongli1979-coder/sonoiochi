import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, ops, nn, context
from functools import wraps


class Net(nn.Cell):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def construct(self, *inputs, **kwargs):
        return self.func(*inputs, **kwargs)


def run_with_cell(fn):
    if fn is None:
        raise ValueError("fn cannot be none!")

    @wraps(fn)
    def wrapper(*args, **kwargs):
        cell_obj = Net(fn)
        return cell_obj(*args, **kwargs)

    return wrapper


@run_with_cell
def softmax_forward_func(x, dim):
    return mint.nn.functional.softmax(x, dim)


@run_with_cell
def softmax_backward_func(x, dim):
    return ops.grad(softmax_forward_func, (0,))(x, dim)


@run_with_cell
def upsample_nearest_forward_func(x, size=None, scale_factor=None):
    return mint.nn.functional.interpolate(x, size, scale_factor, "nearest")


@run_with_cell
def upsample_nearest_backward_func(x, size=None, scale_factor=None):
    return ops.grad(upsample_nearest_forward_func, (0,))(x, size, scale_factor)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_softmax(mode):
    """
    Feature: Ops
    Description: test op softmax
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    # test_cases = [(shape, dim)...]
    test_cases = [((128, 256, 77), -1),
                  ((128, 256, 256), -1),
                  ((24, 4096, 4096), -1),
                  ((24, 4096, 77), -1)]
    for shape, dim in test_cases:
        input_np = np.random.rand(*shape).astype(np.float16)

        input_ms = ms.Tensor(input_np)
        output_ms = softmax_forward_func(input_ms, dim)
        input_grad_ms = softmax_backward_func(input_ms, dim)

        input_torch = torch.from_numpy(input_np.astype(np.float32))
        input_torch.requires_grad = True
        output_torch = torch.nn.functional.softmax(input_torch, dim)
        grad = torch.from_numpy(np.ones(shape).astype(np.float32))
        output_torch.backward(grad)
        input_grad_torch = input_torch.grad

        assert np.allclose(output_ms.asnumpy(), output_torch.detach().numpy().astype(np.float16), 1e-03, 1e-03)
        assert np.allclose(input_grad_ms.asnumpy(), input_grad_torch.numpy().astype(np.float16), 1e-03, 1e-03)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_upsample_nearest2d(mode):
    """
    Feature: Ops
    Description: test op UpsampleNearest2D
    Expectation: expect correct result.
    """
    test_cases = [((64, 448, 32, 32), (64, 64)),
                  ((64, 448, 16, 16), (32, 32)),
                  ((3, 1280, 8, 8), (16, 16)),
                  ((3, 1280, 4, 4), (8, 8))]
    for shape, out_size in test_cases:
        input_np = np.random.rand(*shape).astype(np.float16)

        input_ms = ms.Tensor(input_np)
        output_ms = upsample_nearest_forward_func(input_ms, out_size)
        input_grad_ms = upsample_nearest_backward_func(input_ms, out_size)

        input_torch = torch.from_numpy(input_np.astype(np.float32))
        input_torch.requires_grad = True
        output_torch = torch.nn.functional.interpolate(input_torch, out_size)
        grad = torch.from_numpy(np.ones(output_torch.shape).astype(np.float32))
        output_torch.backward(grad)
        input_grad_torch = input_torch.grad

        assert np.allclose(output_ms.asnumpy(), output_torch.detach().numpy().astype(np.float16), 1e-03, 1e-03)
        assert np.allclose(input_grad_ms.asnumpy(), input_grad_torch.numpy().astype(np.float16), 1e-03, 1e-03)
