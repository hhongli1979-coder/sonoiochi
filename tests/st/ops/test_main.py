import os
import test_ops_abs as opsabs
from mindspore.ops import operations as P
from tests.st.utils import test_utils
import test_ops_adaptive_avg_pool1d as oaap1d
import test_ops_adaptive_avg_pool2d_ext as oaap2d
import test_ops_add as oadd
import test_ops_add_layer_norm as oaddln
import test_ops_all as oall
import test_ops_argmax_ext as oae
import test_ops_broadcast_to as obt
import test_ops_batchnormext as obat
import test_mint_arange as tma
import test_ops_dstack as tod
import test_ops_expm1 as toe
import test_ops_greater_equal as toge
import test_ops_masked_fill as tomf
import test_ops_bitwise_left_right_shift as toblrs
from tests.mark_utils import arg_mark
import mindspore.common.dtype as mstype
from tests.st.common.multi_process_actuator import run_cases_multi_process
import numpy as np
import mindspore as ms
from mindspore import Tensor, ops
from mindspore import context
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP
from mindspore import mint, int32, int64, float32
from tests.st.common.random_generator import generate_numpy_ndarray_by_randn
from mindspore.mint.special import expm1 as special_expm1
from mindspore.mint import expm1
from mindspore.ops import masked_fill


@test_utils.run_test_with_On
def ops_expm1_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function expm1 forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_numpy_ndarray_by_randn((2, 3, 4, 5), np.float32, 'x')
    output_f = toe.expm1_forward_func(ms.Tensor(x))
    output_f_special = toe.expm1_special_forward_func(ms.Tensor(x))
    expect_f = toe.expm1_expect_forward_func(x)
    np.testing.assert_allclose(output_f.asnumpy(), expect_f, rtol=1e-3)
    np.testing.assert_allclose(output_f_special.asnumpy(), expect_f, rtol=1e-3)

    # backward
    x2 = np.random.randn(2, 3, 4, 5).astype(np.float32)
    output_b = toe.expm1_backward_func(ms.Tensor(x2))
    expect_b = np.expm1(x2) + 1
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)


@test_utils.run_test_with_On
def ops_expm1_bf16(context_mode):
    """
    Feature: pyboost function.
    Description: test function expm1 bfloat16 forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    input_bf16 = ms.Tensor([-4.2, 2.4, -0.3, -1.2, 5.1], dtype=ms.bfloat16)
    output_f = toe.expm1_forward_func(input_bf16)
    expect_f = np.array([-0.984375, 10.0625, -0.259765, -0.699218, 162.0])
    np.testing.assert_allclose(output_f.float().asnumpy(), expect_f, rtol=4e-3, atol=4e-3)


@test_utils.run_test_with_On
def ops_expm1_vmap(context_mode):
    """
    Feature: pyboost function.
    Description: test function expm1 vmap feature.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = toe.generate_random_input((2, 3, 4, 5), np.float32)
    output = toe.expm1_vmap_func(ms.Tensor(x))
    expect = toe.expm1_expect_forward_func(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


def expm1_dynamic_shape():
    """
    Feature: Test dynamic shape.
    Description: test function expm1 dynamic feature.
    Expectation: expect correct result.
    """
    ms_data1 = toe.generate_random_input((2, 3, 4, 5), np.float32)
    ms_data2 = toe.generate_random_input((3, 4, 5, 6, 7), np.float32)
    TEST_OP(toe.expm1_forward_func
            , [[ms.Tensor(ms_data1)], [ms.Tensor(ms_data2)]]
            , 'expm1')

def ops_dstack_dynamic():
    """
    Feature: mint.dstack
    Description: test function dstack_forward_func with dynamic shape and dynamic rank
    Expectation: success
    """
    inputs1 = [tod.generate_random_input((2, 3, 2, 5), np.float32), tod.generate_random_input((2, 3, 2, 5), np.float32)]
    inputs2 = [tod.generate_random_input((3, 5, 2), np.float32), tod.generate_random_input((3, 5, 2), np.float32)]
    TEST_OP(
        tod.dstack_forward_func,
        [[ms.Tensor(inputs1[0]), ms.Tensor(inputs1[1])], [ms.Tensor(inputs2[0]), ms.Tensor(inputs2[1])]],
        'dstack',
        disable_input_check=True,
        disable_yaml_check=True,
        disable_mode=["GRAPH_MODE"],
    )

def left_shift_right_shift_normal(mode):
    """
    Feature: tensor.bitwise_left_shift & tensor.bitwise_right_shift
    Description: Verify the result of the above tensor apis
    Expectation: success
    """
    ms.set_context(mode=mode)
    x = ms.Tensor(np.array([[1024, 5, 6]]), ms.int32)
    left = toblrs.Left()
    right = toblrs.Right()

    other_left = ms.Tensor(np.array([2]), ms.int32)
    other_right = ms.Tensor(np.array([1]), ms.int32)

    left_output = left(x, other_left)
    right_output = right(x, other_right)

    expected_left = np.array([4096, 20, 24], np.int32)
    expected_right = np.array([512, 2, 3], np.int32)

    assert left_output.dtype == x.dtype
    assert right_output.dtype == x.dtype
    assert np.allclose(left_output.asnumpy(), expected_left)
    assert np.allclose(right_output.asnumpy(), expected_right)


def arange_forward(mode):
    """
    Feature: mint.arange
    Description: Verify the result of arange forward
    Expectation: success
    """
    ms.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={'jit_level': 'O0'})
    cases = [
        {
            'args': (1, 6),
            'kwargs': {},
            'expected': np.array(range(1, 6)),
            'dtype': int64
        },
        {
            'args': (0, 5.5, 1.2),
            'kwargs': {},
            'expected': np.array([0, 1.2, 2.4, 3.6, 4.8]),
            'dtype': float32
        },
        {
            'args': (10.0,),
            'kwargs': {'dtype': int32},
            'expected': np.array(range(10)),
            'dtype': int32
        }
    ]

    for case in cases:
        res = tma.arange_forward(*case['args'], **case['kwargs'])
        assert np.allclose(res.asnumpy(), case['expected'])
        assert res.dtype == case['dtype']

def forward_dynamic_shape():
    """
    Feature: mint.arange
    Description: Verify the result of arange forward with dynamic shape
    Expectation: success
    """
    inputs1 = [[1, 10, 2], [0, 6, 1]]
    inputs2 = [[5, 0.1, -1.2], [0, 5.5, 1.2]]
    TEST_OP(tma.arange_forward, inputs1, 'arange', disable_mode=['GRAPH_MODE'], disable_grad=True, disable_yaml_check=True)
    TEST_OP(tma.arange_forward, inputs2, 'arange', disable_mode=['GRAPH_MODE'], disable_grad=True, disable_yaml_check=True)


def batchnormext_normal(is_training, mode):
    """
    Feature: Ops.
    Description: test BatchNorm.
    Expectation: expect correct result.
    """
    context.set_context(mode=mode)
    x = obat.Tensor((3 * np.ones(16)).reshape(2, 2, 1, 4).astype(np.float32))
    scale = obat.Tensor(np.ones(2).astype(np.float32))
    bias = obat.Tensor(np.ones(2).astype(np.float32))
    mean = obat.Tensor(np.ones(2).astype(np.float32))
    variance = obat.Tensor(np.ones(2).astype(np.float32))

    expect = None
    if is_training:
        expect = np.array([1.0000305])
    else:
        expect = np.array([2.99999])
    expect = expect.repeat(16).astype(np.float32).reshape(2, 2, 1, 4)

    output = obat.batch_norm_forward_func(x, scale, bias, mean, variance,
                                     is_training)
    assert np.allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)

    grad = obat.batch_norm_backward_func(x, scale, bias, mean, variance,
                                    is_training)
    grad_expect = None
    if is_training:
        grad_expect = np.array([0.])
    else:
        grad_expect = np.array([0.999995])
    grad_expect = grad_expect.repeat(16).astype(np.float32).reshape(2, 2, 1, 4)

    assert np.allclose(grad.asnumpy(), grad_expect, rtol=1e-4, atol=1e-4)


@test_utils.run_test_with_On
def broadcast_to_forward(mode):
    """
    Feature: Ops.
    Description: test broadcast_to.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    shape = (128, 1, 77, 77)
    x_np = np.arange(128).reshape((128, 1, 1, 1)).astype(np.float32)
    x = obt.Tensor(x_np)
    out = obt.broadcast_to_forward_func(x, shape)
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(out.asnumpy(), expect)

def broadcast(context_mode):
    """
    Feature: pyboost function.
    Description: test function broadcast_to forward.
    Expectation: expect correct result.
    """
    context.set_context(mode=context_mode)

    shape = (4, 5, 2, 3, 4, 5, 6)
    x_np = np.random.rand(2, 3, 1, 5, 1).astype(np.float32)
    output = P.BroadcastTo(shape)(obt.Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (3, 5, 7, 4, 5, 6)
    x_np = np.arange(20).reshape((4, 5, 1)).astype(np.int32)
    output = P.BroadcastTo(shape)(obt.Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (8, 5, 7, 4, 5, 6)
    x_np = np.arange(24).reshape((1, 4, 1, 6)).astype(np.bool)
    output = P.BroadcastTo(shape)(obt.Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (3, 4, 5, 2, 3, 4, 5, 7)
    x_np = np.random.rand(2, 3, 1, 5, 1).astype(np.float16)
    output = P.BroadcastTo(shape)(obt.Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (3, 4, 5, 6)
    x_np = np.random.rand(3, 1, 5, 1).astype(np.float32)
    output = P.BroadcastTo(shape)(obt.Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    x1_np = np.random.rand(3, 1, 5, 1).astype(np.float16)
    output = P.BroadcastTo(shape)(obt.Tensor(x1_np))
    expect = np.broadcast_to(x1_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (2, 3, 4, 5)
    x1_np = np.random.rand(4, 5).astype(np.float32)
    output = P.BroadcastTo(shape)(obt.Tensor(x1_np))
    expect = np.broadcast_to(x1_np, shape)
    assert np.allclose(output.asnumpy(), expect)



def ops_argmax_ext_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function argmax forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = oae.generate_random_input((2, 3, 4, 5), np.float32)
    dim = 0
    keepdim = False
    output = oae.argmax_ext_forward_func(ms.Tensor(x), dim, keepdim)
    expect = oae.generate_expect_forward_output(x, dim, keepdim)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)

    x1 = oae.GenInputData(np.float32, (2, 3, 4, 5))
    output = oae.argmax_ext_backward_func(ms.Tensor(x1), dim, keepdim)
    expect = oae.generate_expect_backward_output(x1, dim, keepdim)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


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

def greater_equal_op(mode):
    """
    Feature: test greater equal op
    Description: test greater equal run by pyboost
    Expectation: expect correct forward result.
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([1, 2]).astype(np.float32))
    y = Tensor(np.array([2, 1]).astype(np.float32))
    net = toge.GreaterEqualNet()
    output = net(x, y)
    assert np.allclose(output.asnumpy(), [False, True])

    ## auto grad
    x = Tensor(np.array([1, 2]).astype(np.float32))
    y = Tensor(np.array([2, 1]).astype(np.float32))
    net = toge.GreaterEqualNet()
    grads = ms.grad(net)(x, y)
    expect_out = np.array([0., 0., 0.]).astype(np.float32)
    assert np.allclose(grads[0].asnumpy(), expect_out, rtol=1e-4)

def greater_equal_op_vmap(mode):
    """
    Feature: test greater equal op
    Description: test greater equal run by pyboost
    Expectation: expect correct forward result.
    """
    ms.set_context(mode=mode)
    x = Tensor(np.array([[1, 2, 3], [3, 2, 1]]).astype(np.float32))
    y = Tensor(np.array([[2, 2, 2], [2, 2, 2]]).astype(np.float32))
    net = toge.GreaterEqualNet()
    out = ops.vmap(net, in_axes=0, out_axes=0)(x, y)
    expect_out = np.array([[False, True, True], [True, True, False]]).astype(np.bool)
    np.testing.assert_array_equal(out.asnumpy(), expect_out)


def greater_equal_op_dynamic_shape(mode):
    """
    Feature: test greater equal op
    Description: test greater equal run by pyboost
    Expectation: expect correct forward result.
    """
    ms.context.set_context(mode=mode)
    x_dyn = ms.Tensor(shape=[None], dtype=ms.float32)
    y_dyn = ms.Tensor(shape=[None], dtype=ms.float32)
    x = Tensor(np.array([1, 2, 4]).astype(np.float32))
    y = Tensor(np.array([2, 4, 3]).astype(np.float32))
    net = toge.GreaterEqualNet()
    expect_out = net(x, y)
    net.set_inputs(x_dyn, y_dyn)
    output = net(x, y)
    np.testing.assert_allclose(output.asnumpy(), expect_out.asnumpy(), rtol=1e-4)


def greater_equal_op_dynamic_rank(mode):
    """
    Feature: test greater equal op
    Description: test greater equal run by pyboost
    Expectation: expect correct forward result.
    """
    ms.context.set_context(mode=mode)
    x = Tensor(np.random.randn(10, 2, 20, 59, 19), ms.float32)
    y = Tensor(np.random.randn(10, 2, 20, 59, 19), ms.float32)
    x_dyn = Tensor(shape=None, dtype=x.dtype)
    y_dyn = Tensor(shape=None, dtype=y.dtype)
    net = toge.GreaterEqualNet()
    expect_out = net(x, y)
    net.set_inputs(x_dyn, y_dyn)
    output = net(x, y)
    np.testing.assert_allclose(output.asnumpy(), expect_out.asnumpy(), rtol=1e-4)


def greater_equal_dynamic_shape():
    """
    Feature: Test greater equal with dynamic shape in graph mode.
    Description: call ops.greater_equal with valid input and index.
    Expectation: return the correct value.
    """
    ms_data1 = toge.GenInputData(np.float32, (3, 4, 5))
    ms_data2 = toge.GenInputData(np.float32, (3, 4, 5))

    ms_data3 = toge.GenInputData(np.float32, (5, 5, 5, 5))
    ms_data4 = toge.GenInputData(np.float32, (5, 5, 5, 5))
    TEST_OP(toge.call_ge, [[ms_data1, ms_data2], [ms_data3, ms_data4]], 'greater_equal', disable_grad=True)


def ops_masked_fill_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function masked_fill forward and backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    input_shape = (77, 77)
    input_x = np.random.randn(*input_shape).astype(np.float32)
    mask_arry = np.random.choice([True, False], size=[77, 77])
    mask = ms.Tensor(mask_arry, dtype=ms.bool_)
    output = tomf.masked_fill_forward_func(ms.Tensor(input_x), mask, 0.0)
    expect_output = tomf.np_masked_fill_forward_func(input_x, mask_arry, 0.0)
    np.testing.assert_allclose(output.asnumpy(), expect_output, rtol=1e-3)

    input_x1 = ms.Tensor(np.array([1., 2., 3., 4.]).astype(np.float32))
    mask = ms.Tensor(np.array([True, True, False, True]).astype(np.bool_))
    input_x_output, mask_output = tomf.masked_fill_backward_func(input_x1, mask, 0.5)
    expect_input_x_output = np.asarray([0., 0., 1., 0.]).astype(np.float32)
    np.testing.assert_allclose(input_x_output.asnumpy(), expect_input_x_output, rtol=1e-3)
    expect_mask_output = np.asarray([0., 0., 0., 0.]).astype(np.float32)
    np.testing.assert_allclose(mask_output.asnumpy(), expect_mask_output, rtol=1e-3)

def ops_masked_fill_vmap(context_mode):
    """
    Feature: pyboost function.
    Description: test function masked_fill vmap feature.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    input_x = ms.Tensor(np.array([[[1., 2., 3., 4.]]]).astype(np.float32))
    mask = ms.Tensor(np.array([[[True, True, False, True]]]).astype(np.bool_))
    value = ms.Tensor(np.array([[0.5]]).astype(np.float32))
    nest_vmap = ops.vmap(ops.vmap(tomf.masked_fill_forward_func, in_axes=(0, 0, 0)), in_axes=(0, 0, 0))
    output = nest_vmap(input_x, mask, value)
    expect_out = tomf.masked_fill_forward_func(input_x, mask, 0.5)
    np.testing.assert_allclose(output.asnumpy(), expect_out.asnumpy(), rtol=1e-3)

def ops_masked_fill_forward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function masked_fill forward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    input_x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    mask_dyn = ms.Tensor(shape=[None, None], dtype=ms.bool_)
    test_cell = test_utils.to_cell_obj(tomf.masked_fill_forward_func)
    test_cell.set_inputs(input_x_dyn, mask_dyn, 0.5)
    input_x1 = ms.Tensor(np.array([[1.]]).astype(np.float32))
    mask1 = ms.Tensor(np.array([[True]]).astype(np.bool_))
    output1 = test_cell(input_x1, mask1, 0.5)
    expect_output1 = np.asarray([[0.5]]).astype(np.float32)
    np.testing.assert_allclose(output1.asnumpy(), expect_output1, rtol=1e-3)
    input_x2 = ms.Tensor(np.array([[1, 2],
                                   [3, 4]]).astype(np.float32))
    mask2 = ms.Tensor(np.array([[True, True],
                                [False, True]]).astype(np.bool_))
    output2 = test_cell(input_x2, mask2, 0.5)
    expect_output2 = np.asarray([[0.5, 0.5],
                                 [3., 0.5]]).astype(np.float32)
    np.testing.assert_allclose(output2.asnumpy(), expect_output2, rtol=1e-3)

def ops_masked_fill_forward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function masked_fill forward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    input_x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    mask_dyn = ms.Tensor(shape=None, dtype=ms.bool_)
    test_cell = test_utils.to_cell_obj(tomf.masked_fill_forward_func)
    test_cell.set_inputs(input_x_dyn, mask_dyn, 0.5)
    input_x1 = ms.Tensor(np.array([1., 2., 3., 4.]).astype(np.float32))
    mask1 = ms.Tensor(np.array([True, True, False, True]).astype(np.bool_))
    output1 = test_cell(input_x1, mask1, 0.5)
    expect_output1 = np.asarray([0.5, 0.5, 3., 0.5]).astype(np.float32)
    np.testing.assert_allclose(output1.asnumpy(), expect_output1, rtol=1e-3)
    input_x2 = ms.Tensor(np.array([[1, 2],
                                   [3, 4]]).astype(np.float32))
    mask2 = ms.Tensor(np.array([[True, True],
                                [False, True]]).astype(np.bool_))
    output2 = test_cell(input_x2, mask2, 0.5)
    expect_output2 = np.asarray([[0.5, 0.5],
                                 [3., 0.5]]).astype(np.float32)
    np.testing.assert_allclose(output2.asnumpy(), expect_output2, rtol=1e-3)

def ops_masked_fill_backward_dynamic_shape(context_mode):
    """
    Feature: pyboost function.
    Description: test function masked_fill backward with dynamic shape.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    if context_mode == ms.GRAPH_MODE and ms.context.get_context("device_target") == "Asecnd":
        os.environ["MS_DISABLE_KERNEL_BACKOFF"] = "0"
    input_x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
    mask_dyn = ms.Tensor(shape=[None, None], dtype=ms.bool_)
    test_cell = test_utils.to_cell_obj(tomf.masked_fill_backward_func)
    test_cell.set_inputs(input_x_dyn, mask_dyn, 0.5)

    input_x1 = ms.Tensor(np.array([[1.]]).astype(np.float32))
    mask1 = ms.Tensor(np.array([[False]]).astype(np.bool_))
    input_x_output1, mask_output1 = test_cell(input_x1, mask1, 0.5)
    expect_input_x_output1 = np.asarray([[1.]]).astype(np.float32)
    np.testing.assert_allclose(input_x_output1.asnumpy(), expect_input_x_output1, rtol=1e-3)
    expect_mask_output1 = np.asarray([[0.]]).astype(np.float32)
    np.testing.assert_allclose(mask_output1.asnumpy(), expect_mask_output1, rtol=1e-3)

    input_x2 = ms.Tensor(np.array([[1, 2],
                                   [3, 4]]).astype(np.float32))
    mask2 = ms.Tensor(np.array([[True, True],
                                [False, True]]).astype(np.bool_))
    input_x_output2, mask_output2 = test_cell(input_x2, mask2, 0.5)
    expect_input_x_output2 = np.asarray([[0., 0.], [1., 0.]]).astype(np.float32)
    np.testing.assert_allclose(input_x_output2.asnumpy(), expect_input_x_output2, rtol=1e-3)
    expect_mask_output2 = np.asarray([[0., 0.], [0., 0.]]).astype(np.float32)
    np.testing.assert_allclose(mask_output2.asnumpy(), expect_mask_output2, rtol=1e-3)
    if context_mode == ms.GRAPH_MODE and ms.context.get_context("device_target") == "Asecnd":
        del os.environ["MS_DISABLE_KERNEL_BACKOFF"]

def ops_masked_fill_backward_dynamic_rank(context_mode):
    """
    Feature: pyboost function.
    Description: test function masked_fill backward with dynamic rank.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    if context_mode == ms.GRAPH_MODE and ms.context.get_context("device_target") == "Asecnd":
        os.environ["MS_DISABLE_KERNEL_BACKOFF"] = "0"
    input_x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    mask_dyn = ms.Tensor(shape=None, dtype=ms.bool_)
    test_cell = test_utils.to_cell_obj(tomf.masked_fill_backward_func)
    test_cell.set_inputs(input_x_dyn, mask_dyn, 0.5)

    input_x1 = ms.Tensor(np.array([1., 2., 3., 4.]).astype(np.float32))
    mask1 = ms.Tensor(np.array([True, True, False, True]).astype(np.bool_))
    input_x_output1, mask_output1 = test_cell(input_x1, mask1, 0.5)
    expect_input_x_output1 = np.asarray([0., 0., 1., 0.]).astype(np.float32)
    np.testing.assert_allclose(input_x_output1.asnumpy(), expect_input_x_output1, rtol=1e-3)
    expect_mask_output1 = np.asarray([0., 0., 0., 0.]).astype(np.float32)
    np.testing.assert_allclose(mask_output1.asnumpy(), expect_mask_output1, rtol=1e-3)

    input_x2 = ms.Tensor(np.array([[1, 2],
                                   [3, 4]]).astype(np.float32))
    mask2 = ms.Tensor(np.array([[True, True],
                                [False, True]]).astype(np.bool_))
    input_x_output2, mask_output2 = test_cell(input_x2, mask2, 0.5)
    expect_input_x_output2 = np.asarray([[0., 0.], [1., 0.]]).astype(np.float32)
    np.testing.assert_allclose(input_x_output2.asnumpy(), expect_input_x_output2, rtol=1e-3)
    expect_mask_output2 = np.asarray([[0., 0.], [0., 0.]]).astype(np.float32)
    np.testing.assert_allclose(mask_output2.asnumpy(), expect_mask_output2, rtol=1e-3)
    if context_mode == ms.GRAPH_MODE and ms.context.get_context("device_target") == "Asecnd":
        del os.environ["MS_DISABLE_KERNEL_BACKOFF"]

def ops_masked_fill_forward_with_broadcast(context_mode, param_jit_level):
    """
    Feature: pyboost function.
    Description: test function masked_fill forward.
    Expectation: expect correct result.
    """
    ms.set_context(jit_level=param_jit_level)
    ms.context.set_context(mode=context_mode)
    input_x = ms.Tensor(np.array([[1., 2.]]).astype(np.float32))
    mask = ms.Tensor(np.array([[False], [True]]).astype(np.bool_))
    output = tomf.masked_fill_forward_func(input_x, mask, 0.5)
    expect_output = np.asarray([[1, 2], [0.5, 0.5]]).astype(np.float32)
    np.testing.assert_allclose(output.asnumpy(), expect_output, rtol=1e-3)

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_ops_log_normal():
    """
    Feature: pyboost function.
    Description: test function log1p hand log forward and backward.
    Expectation: expect correct result.
    """
    testcase_list = []
    for param in [1]:
        for func in [abs_backward, ops_forward, ops_all_forward, ops_argmax_ext_normal, arange_forward,
                     left_shift_right_shift_normal, ops_expm1_vmap,ops_expm1_bf16, ops_expm1_normal,
                     greater_equal_op_dynamic_rank,greater_equal_op_dynamic_shape,greater_equal_op_vmap,
                     greater_equal_op,ops_masked_fill_normal, ops_masked_fill_backward_dynamic_rank,
                     ops_masked_fill_backward_dynamic_shape,ops_masked_fill_forward_dynamic_rank,
                     ops_masked_fill_forward_dynamic_shape,ops_masked_fill_vmap]:
            testcase_list.append((func, param))
        for param1 in ["O2", "O0"]:
            testcase_list.append((ops_masked_fill_forward_with_broadcast, param, param1))

    for param1 in [True, False]:
        for param2 in [context.GRAPH_MODE, context.PYNATIVE_MODE]:
            testcase_list.append((batchnormext_normal, param1, param2))
    for func in [expm1_dynamic_shape,forward_dynamic_shape,greater_equal_dynamic_shape]:
        testcase_list.append((func,))
    result = run_cases_multi_process(testcase_list)
    print(f"{result.count(True)} {len(result)}")
    assert "False" not in str(result)
