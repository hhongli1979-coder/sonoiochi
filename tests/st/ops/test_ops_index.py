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
import pytest
import numpy as np
import mindspore as ms
from mindspore.ops import index
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils
from tests.st.ops.dynamic_shape.test_op_utils import TEST_OP

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

@test_utils.run_with_cell
def index_forward_func(x, indices):
    return index(x, indices)

@test_utils.run_with_cell
def index_backward_func(x, indices):
    return ms.grad(index_forward_func, (0,))(x, indices)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b']
          , level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('context_mode', [ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_index_forward(context_mode):
    """
    Feature: pyboost function.
    Description: test function index forward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_random_input((4, 3, 2, 4), np.float64)
    ind_int_0 = np.array([[0, 1], [1, 2], [2, 1]], dtype=np.int32)
    ind_int_1 = np.array([[1, 2]], dtype=np.int32)
    # special case tensor shape(0,)
    ind_shape_zero = ms.numpy.empty(0, dtype=ms.numpy.int64)
    ind_int_2 = np.array([1, 0], dtype=np.int32)
    # bool
    ind_bool_1 = np.array([1, 0, 1], dtype=np.bool_)
    # uint8
    ind_uint8_1 = np.array([1, 0, 1], dtype=np.uint8)

    ## list
    ### single
    output_list_s_f_int_1 = index_forward_func(ms.Tensor(x), [ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)])
    output_list_s_f_int_2 = index_forward_func(ms.Tensor(x), [ms.Tensor(ind_int_0)
                                                              , ms.Tensor(ind_int_1), ms.Tensor(ind_shape_zero)])
    expect_list_s_f_int = x[[ind_int_0, ind_int_1]]
    np.testing.assert_allclose(output_list_s_f_int_1.asnumpy(), expect_list_s_f_int, rtol=1e-3)
    np.testing.assert_allclose(output_list_s_f_int_2.asnumpy(), expect_list_s_f_int, rtol=1e-3)

    output_list_s_f_bool = index_forward_func(ms.Tensor(x), [ms.Tensor(ind_int_2), ms.Tensor(ind_bool_1)])
    expect_list_s_f_bool = x[[ind_int_2, ind_bool_1]]
    np.testing.assert_allclose(output_list_s_f_bool.asnumpy(), expect_list_s_f_bool, rtol=1e-3)

    output_list_s_f_uint8 = index_forward_func(ms.Tensor(x), [ms.Tensor(ind_int_2), ms.Tensor(ind_uint8_1)])
    # the bool and uint8 is same for pta
    expect_list_s_f_uint8 = x[[ind_int_2, ind_bool_1]]
    np.testing.assert_allclose(output_list_s_f_uint8.asnumpy(), expect_list_s_f_uint8, rtol=1e-3)

    ### multi
    indices_list_m_f_1 = [ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)]
    indices_list_m_f_2 = [ms.Tensor(ind_int_0),]
    output_list_m_f = index_forward_func(index_forward_func(ms.Tensor(x), indices_list_m_f_1), indices_list_m_f_2)
    expect_list_m_f = x[[ind_int_0, ind_int_1]][[ind_int_0,]]
    np.testing.assert_allclose(output_list_m_f.asnumpy(), expect_list_m_f, rtol=1e-3)

    ## tuple
    output_tuple_s_f_1 = index_forward_func(ms.Tensor(x), (ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)))
    output_tuple_s_f_2 = index_forward_func(ms.Tensor(x)
                                            , (ms.Tensor(ind_int_0), ms.Tensor(ind_int_1), ms.Tensor(ind_shape_zero)))
    expect_tuple_s_f = x[(ind_int_0, ind_int_1)]
    np.testing.assert_allclose(output_tuple_s_f_1.asnumpy(), expect_tuple_s_f, rtol=1e-3)
    np.testing.assert_allclose(output_tuple_s_f_2.asnumpy(), expect_tuple_s_f, rtol=1e-3)

    ## IndexError:size (indices_list) > rank input
    with pytest.raises(IndexError):
        output_index_error = index_forward_func(ms.Tensor(x), [ms.Tensor(ind_int_1)] * (len(x.shape) + 1))
        print(output_index_error)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b']
          , level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('context_mode', [ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_index_backward(context_mode):
    """
    Feature: pyboost function.
    Description: test function index backward.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((4, 3, 2, 4), np.float64)
    ind_int_0 = np.array([[0, 1], [1, 2], [2, 1]], dtype=np.int32)
    ind_int_1 = np.array([[1, 2]], dtype=np.int32)
    ## ms
    indices_b = [ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)]
    test_cell = test_utils.to_cell_obj(index_backward_func)
    test_cell.set_inputs(ms.Tensor(x), indices_b)
    output_b = test_cell(ms.Tensor(x), indices_b)
    ## numpy
    output_list_s_f_int_1 = index_forward_func(ms.Tensor(x), [ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)])
    grads = np.ones(output_list_s_f_int_1.shape, np.float64)
    tmp = np.zeros(x.shape)
    expect_b = np.zeros(x.shape)
    ### The original value does not exist.When the value of grads is 1,It can be avoided.
    tmp[[ind_int_0, ind_int_1]] = grads
    for i in np.nditer([ind_int_0, ind_int_1]):
        expect_b[i] += tmp[i]
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_index_bf16(context_mode):
    """
    Feature: pyboost function.
    Description: test function index forward(bf16).
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((5, 6, 4, 3, 2, 4), np.float64)
    ind_int_0 = np.array([[0, 1], [1, 3], [2, 1]], dtype=np.int32)
    ind_int_1 = np.array([[0, 4]], dtype=np.int32)

    output = index_forward_func(ms.Tensor(x, dtype=ms.bfloat16), [ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)])
    expect = x[[ind_int_0, ind_int_1]]
    np.testing.assert_allclose(output.float().asnumpy(), expect, rtol=4e-3, atol=4e-3)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b']
          , level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_index_dynamic_shape():
    """
    Feature: Test dynamic shape.
    Description: test function index  dynamic feature.
    Expectation: expect correct result.
    """
    ms_data1 = generate_random_input((4, 3, 2, 4), np.float64)
    ind_int_0 = np.array([[1, 1], [0, 2], [2, 1]], dtype=np.int32)
    ind_int_1 = np.array([[0, 1]], dtype=np.int32)

    ms_data2 = generate_random_input((3, 4, 5, 6, 7), np.float64)
    ind_shape_zero = np.array([[0, 1], [1, 1], [2, 1]], dtype=np.int32)
    TEST_OP(index_forward_func
            , [[ms.Tensor(ms_data1), [ms.Tensor(ind_int_0), ms.Tensor(ind_int_1)]],
               [ms.Tensor(ms_data2), [ms.Tensor(ind_shape_zero)]]]
            , 'index'
            , disable_mode=['GRAPH_MODE', 'GRAPH_MODE_O0']
            , disable_grad=True)
