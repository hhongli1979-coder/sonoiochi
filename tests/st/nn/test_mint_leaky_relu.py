import numpy as np
import pytest
import mindspore as ms
from mindspore import mint, jit, JitConfig
from tests.st.utils import test_utils
from tests.mark_utils import arg_mark
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype), 0.1


def generate_expect_forward_output(x, negative_slope):
    return np.where(x > 0, x, negative_slope * x)


def generate_expect_backward_output(x, negative_slope):
    return np.where(x > 0, 1, negative_slope)


@test_utils.run_with_cell
def LeakyReLU_forward(x, negative_slope):
    op = mint.nn.LeakyReLU(negative_slope)
    return op(x)


@test_utils.run_with_cell
def LeakyReLU_grad(x, negative_slope):
    op = mint.nn.LeakyReLU(negative_slope)
    return ms.grad(op)(x)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_leaky_relu_net(mode):
    """
    Feature: LeakyReLU
    Description: Verify the result of mint.nn.LeakyReLU network.
    Expectation: success
    """
    x, negative_slope = generate_random_input((2, 3), np.float32)

    expect_forward = generate_expect_forward_output(x, negative_slope)
    expect_grad = generate_expect_backward_output(x, negative_slope)

    x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = LeakyReLU_forward(x, negative_slope)
        out_grad = LeakyReLU_grad(x, negative_slope)
    elif mode == 'KBK':
        output = (jit(LeakyReLU_forward, jit_config=JitConfig(jit_level="O0")))(x, negative_slope)
        out_grad = (jit(LeakyReLU_grad, jit_config=JitConfig(jit_level="O0")))(x, negative_slope)
    else:
        output = (jit(LeakyReLU_forward, jit_config=JitConfig(jit_level="O2")))(x, negative_slope)
        out_grad = (jit(LeakyReLU_grad, jit_config=JitConfig(jit_level="O2")))(x, negative_slope)

    assert np.allclose(output.asnumpy(), expect_forward, rtol=1e-4)
    assert np.allclose(out_grad.asnumpy(), expect_grad, rtol=1e-4)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_mint_leaky_relu_dyn():
    """
    Feature: Dynamic shape of LeakyReLU.
    Description: test LeakyReLU with dynamic rank/shape.
    Expectation: success.
    """
    x1, _ = generate_random_input((2, 3), np.float32)
    x2, _ = generate_random_input((2, 3, 4), np.float32)
    TEST_OP(
        LeakyReLU_forward,
        [[ms.Tensor(x1), 0.02], [ms.Tensor(x2), 1.0]],
        "leaky_relu_ext",
        disable_mode=["GRAPH_MODE", "GRAPH_MODE_O0"],
    )
