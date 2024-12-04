import test.st.ops.multiprocess.test_ops_abs as opsabs
import test.st.ops.multiprocess.test_ops_adaptive_avg_pool1d as oaap1d
import test.st.ops.multiprocess.test_ops_adaptive_avg_pool2d as oaap2d
import test.st.ops.multiprocess.test_ops_add as oadd
import test.st.ops.multiprocess.test_ops_add_layer_norm as oaddln
import test.st.ops.multiprocess.test_ops_all as oall
from tests.mark_utils import arg_mark
import mindspore.common.dtype as mstype
from tests.st.common.multi_process_actuator import run_cases_multi_process
import numpy as np
import mindspore as ms
from mindspore import Tensor
from mindspore import context



def ops_all_forward(context_mode):
    """
    Feature: pyboost function.
    Description: test function all forward.
    Expectation: expect correct result.
    """
    context.set_context(mode=context_mode)
    x = oall.generate_random_input((2, 3, 4, 5), np.float32)
    axis = None
    keep_dims = True
    output = oall.all_forward_func(ms.Tensor(x), axis, keep_dims)
    expect = oall.generate_expect_forward_output(x, axis, keep_dims)
    np.testing.assert_equal(output.asnumpy(), expect)


def add_layer_norm(tensor_type, context_mode, addtion_out):
    """
    Feature: test add_layer_norm fusion in kbk mode
    Description: test add_layer_norm.
    Expectation: the result is the same with aclnn version of two ops
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    x1 = oaddln.generate_random_input((2, 3), np.float32)
    x2 = oaddln.generate_random_input((2, 3), np.float32)
    gamma = np.ones([3]).astype(np.float32)
    beta = np.zeros([3]).astype(np.float32)
    x1_tensor = Tensor(x1, dtype=tensor_type)
    x2_tensor = Tensor(x2, dtype=tensor_type)
    gamma_tensor = Tensor(gamma, dtype=tensor_type)
    beta_tensor = Tensor(beta, dtype=tensor_type)

    output = oaddln.add_layer_norm(x1_tensor, x2_tensor, gamma_tensor, beta_tensor, 1e-5, addtion_out)
    output_grad = oaddln.add_layer_norm_backward_func(x1_tensor, x2_tensor, gamma_tensor, beta_tensor, 1e-5, addtion_out)
    expect = oaddln.generate_expect_forward_output(x1, x2, gamma, beta)
    expect_grad = oaddln.generate_expect_backward_output(addtion_out)
    np.testing.assert_allclose(output[0].float().asnumpy(), expect[0], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output[1].float().asnumpy(), expect[1], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output[2].float().asnumpy(), expect[2], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output_grad[0].float().asnumpy(), expect_grad[0], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output_grad[1].float().asnumpy(), expect_grad[1], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(output_grad[2].float().asnumpy(), expect_grad[2], rtol=5e-3, atol=5e-3)
    if addtion_out:
        np.testing.assert_allclose(output[3].float().asnumpy(), expect[3], rtol=5e-3, atol=5e-3)


def ops_forward(context_mode):
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)

    add_cell = oadd.AddCell()

    x = np.random.randn(1, 16, 4096, 128).astype(np.float32)
    y = np.random.randn(1, 16, 4096, 128).astype(np.float32)
    alpha = 2.0

    output = add_cell(ms.tensor(x), ms.tensor(y), alpha).asnumpy()
    expect = x + y * alpha

    np.testing.assert_allclose(output, expect, rtol=oadd.rtol)

    add_cell.set_inputs(ms.tensor(shape=[None, None, None, None], dtype=ms.float16),
                        ms.tensor(shape=[None, None, None, None], dtype=ms.float16), alpha)

    x = np.random.randn(64, 20, 77, 77).astype(np.float16)
    y = np.random.randn(64, 1, 77, 77).astype(np.float16)

    output = add_cell(ms.tensor(x), ms.tensor(y), alpha).asnumpy()
    expect = x + y * alpha

    np.testing.assert_allclose(output, expect, rtol=oadd.rtol)

    add_cell.set_inputs(ms.tensor(shape=[None, None, None, None], dtype=ms.float16),
                        ms.tensor(shape=None, dtype=ms.float16), alpha)

    x = np.random.randn(3, 73, 3, 768).astype(np.float16)
    y = np.random.randn(1).astype(np.float16)

    output = add_cell(ms.tensor(x), ms.tensor(y), alpha).asnumpy()
    expect = x + y * alpha

    np.testing.assert_allclose(output, expect, rtol=oadd.rtol)

def adaptive_avg_pool2d(mode):
    """
    Feature: adaptive_avg_pool2d
    Description: Verify the result of adaptive_avg_pool2d.
    Expectation: success
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(jit_config={"jit_level": "O0"}, mode=ms.GRAPH_MODE)
    oaap2d.ops_adpative_avg_pool2d_case1()

def adaptive_avg_pool1d(mode):
    """
    Feature: adaptive_avg_pool1d
    Description: Verify the result of adaptive_avg_pool1d.
    Expectation: success
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(jit_config={"jit_level": "O0"}, mode=ms.GRAPH_MODE)
    oaap1d.ops_adpative_avg_pool1d_case1()


def abs_backward(mode):
    """
    Feature: test abs operator
    Description: test abs backward by pyboost
    Expectation: success
    """
    ms.context.set_context(mode=mode)
    x = Tensor([1.0, -2.0, -3.0], ms.float32)
    output = opsabs.abs_backward_func(x)
    assert np.allclose(output.asnumpy(), [1.0, -1.0, -1.0])
    x = Tensor([1, 0, 0], ms.float32)
    output = opsabs.abs_backward_func(x)
    assert np.allclose(output.asnumpy(), [1.0, 0, 0])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_ops_log_normal():
    """
    Feature: pyboost function.
    Description: test function log1p hand log forward and backward.
    Expectation: expect correct result.
    """
    testcase_list = []
    for param in [ms.GRAPH_MODE, ms.PYNATIVE_MODE]:
        for func in [abs_backward, ops_forward, ops_all_forward]:
            testcase_list.append((func, param))
    for param in ['pynative', 'KBK']:
        for func in [adaptive_avg_pool1d, adaptive_avg_pool2d]:
            testcase_list.append((func, param))
    for param1 in [mstype.float32, mstype.float16, mstype.bfloat16]:
        for param2 in [ms.GRAPH_MODE, ms.PYNATIVE_MODE]:
            for param3 in [True, False]:
                testcase_list.append((add_layer_norm, param1, param2, param3))

    result = run_cases_multi_process(testcase_list)
    print(f"{result.count(True)} {len(result)}")
    assert "False" not in str(result)