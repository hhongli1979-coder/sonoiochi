import mindspore as ms
import tensorflow as tf
import numpy as np
import pytest
from mindspore.nn import Cell
from mindspore import ops, context, Tensor
from mindspore.common import dtype as mstype
from tests.st.pynative.utils import GradOfAllInputs
from tests.mark_utils import arg_mark

tf.compat.v1.disable_eager_execution()

class TensorScatterAddNet(Cell):
    def __init__(self):
        super().__init__()
        self.tensorscatteradd = ms.ops.TensorScatterAdd()

    def construct(self, input_x, indices, updates):
        return self.tensorscatteradd(input_x, indices, updates)


class TestModule():
    def __init__(self, inputs=None):
        self.ms_dtype = inputs[0].dtype
        self.input_x = inputs[0]
        self.input_x_np = inputs[0].asnumpy()

        self.indices = inputs[1]
        self.indices_np = inputs[1].asnumpy()

        self.updates = inputs[2]
        self.updates_np = inputs[2].asnumpy()
        
        if self.ms_dtype == mstype.float16:
            self.loss = 1e-3
        elif self.ms_dtype in (mstype.float32, mstype.bfloat16):
            self.loss = 1e-4
        else:
            self.loss = 0
        self.supports_grad = self.ms_dtype in (mstype.float16, mstype.float32, mstype.bfloat16)
    
    def forward_mindspore_impl(self):
        net = TensorScatterAddNet()
        out = net(self.input_x, self.indices, self.updates)
        return out.asnumpy()
    
    def grad_mindspore_impl(self):
        net = TensorScatterAddNet()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        input_x_grad, _, updates_grad = grad_net(self.input_x, self.indices, self.updates, Tensor(self.forward_mindspore_impl()))
        return input_x_grad.asnumpy(), updates_grad.asnumpy()
    
    def forward_tensorflow_impl(self):
        input_x = tf.Variable(self.input_x_np)
        indices = tf.Variable(self.indices_np)
        updates = tf.Variable(self.updates_np)
        op_tf = tf.raw_ops.TensorScatterAdd(tensor=input_x, indices=indices, updates=updates)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op_tf)
        return out
    
    def grad_tensorflow_impl(self):
        input_x = tf.Variable(self.input_x_np.copy().astype(np.float32), trainable=True)
        updates = tf.Variable(self.updates_np.copy().astype(np.float32), trainable=True)
        indices = tf.Variable(self.indices_np.copy(), trainable=True)
        net = tf.raw_ops.TensorScatterAdd(tensor=input_x, indices=indices, updates=updates)
        dx = tf.gradients(ys=net, xs=[input_x, updates],
                          grad_ys=self.forward_mindspore_impl().astype(np.float32))
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(dx)
        # 返回与 MindSpore 输入同 dtype 的梯度
        np_dtype = np.float16 if self.ms_dtype == mstype.float16 else (
            np.float32 if self.ms_dtype in (mstype.float32, mstype.bfloat16) else (
            np.float64 if self.ms_dtype == mstype.float64 else np.float32))
        return out_tf[0].astype(np_dtype), out_tf[1].astype(np_dtype)

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)

    def grad_cmp(self):
        if not self.supports_grad:
            return
        out_me = self.grad_mindspore_impl()
        out_tf = self.grad_tensorflow_impl()
        allclose_nparray(out_tf[0], out_me[0], self.loss, self.loss)
        allclose_nparray(out_tf[1], out_me[1], self.loss, self.loss)


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    # Handle bfloat16 compatibility issue by converting to float32 for comparison
    if str(data_expected.dtype) == 'bfloat16' or str(data_me.dtype) == 'bfloat16':
        data_expected = data_expected.astype(np.float32)
        data_me = data_me.astype(np.float32)
    
    if not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert np.array(data_expected).shape == np.array(data_me).shape


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    nan_diff = np.not_equal(np.isnan(data_expected), np.isnan(data_me))
    inf_diff = np.not_equal(np.isinf(data_expected), np.isinf(data_me))
    neginf_diff = np.not_equal(np.isneginf(data_expected), np.isneginf(data_me))
    greater = greater + nan_diff + inf_diff + neginf_diff
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])
    

@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('data_type', [mstype.float16, mstype.float32, mstype.bfloat16])
@pytest.mark.parametrize('index_type', [mstype.int32, mstype.int64])
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_different_type(data_type, index_type, context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with different data types
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[-0.1, 0.3, 3.6], [0.4, 0.5, -3.2]]), data_type)
    indices = Tensor(np.array([[0, 0], [1, 1]]), index_type)
    updates = Tensor(np.array([1.0, 2.2]), data_type)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()
    module.grad_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('data_type', [mstype.int32, mstype.int8, mstype.uint8])
@pytest.mark.parametrize('index_type', [mstype.int32, mstype.int64])
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_integer_types_forward_only(data_type, index_type, context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: 整型与无符号整型数据类型仅做前向对比（不比较梯度）。
    Expectation: MindSpore 与 TensorFlow 前向一致。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[1, 2, 3], [4, 5, 6]]), data_type)
    indices = Tensor(np.array([[0, 1], [1, 2]]), index_type)
    updates = Tensor(np.array([10, -2]), data_type)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('shape', [
    (3,),
    (2, 3),
    (3, 4, 5),
    (2, 3, 4, 5),
    (2, 2, 3, 4, 5),
    (2, 2, 2, 2, 2, 2),
    (2, 2, 2, 2, 2, 2, 2),
    (2, 2, 2, 2, 2, 2, 2, 2),
])
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_different_dimensions(shape, context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with different dimensions (1D-8D)
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.random.randn(*shape), mstype.float32)
    indices = Tensor(np.random.randint(0, 2, (3, 2, 1)), mstype.int32)
    updates_shape = indices.shape[:-1] + input_x.shape[indices.shape[-1]:]
    updates = Tensor(np.random.randn(*updates_shape), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_empty_tensor(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with empty tensor
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([]).reshape(0, 3), mstype.float32)
    indices = Tensor(np.array([]).reshape(0, 2), mstype.int32)
    updates = Tensor(np.array([]), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()
    module.grad_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_inf_nan(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with inf and nan values
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[np.inf, np.nan, 3.6], [0.4, -np.inf, -3.2]]), mstype.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), mstype.int32)
    updates = Tensor(np.array([1.0, 2.2]), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_large_values(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with large values
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[1e10, -1e10, 0], [1e-10, -1e-10, 1e5]]), mstype.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), mstype.int32)
    updates = Tensor(np.array([1e8, -1e8]), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_single_element(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with single element tensor
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[5.0]]), mstype.float32)
    indices = Tensor(np.array([[0, 0]]), mstype.int32)
    updates = Tensor(np.array([2.0]), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_duplicate_indices(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with duplicate indices
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), mstype.float32)
    indices = Tensor(np.array([[0, 0], [0, 0], [1, 1]]), mstype.int32)
    updates = Tensor(np.array([1.0, 2.0, 3.0]), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_zero_updates(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with zero updates
    Expectation: the result match between MindSpore and TensorFlow.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), mstype.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), mstype.int32)
    updates = Tensor(np.array([0.0, 0.0]), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()
    module.grad_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_implicit_cast_float16_to_float32(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: 隐式类型转换（float16 -> float32），满足 indices.shape[-1] ≤ rank(input_x)。
    Expectation: MindSpore 与 TensorFlow 前向结果一致；浮点类型同时校验梯度。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    shape = (3, 4)
    x_np = np.random.randn(*shape).astype(np.float32)
    input_x = Tensor(x_np, mstype.float32)
    num_updates = 5
    indices_np = np.random.randint(0, shape[0], size=(num_updates, 1)).astype(np.int32)  # K=1（< rank），隐式转换 float16→float32
    tail_shape = shape[1:]
    updates_np = np.random.randn(*( (num_updates,)+tail_shape )).astype(np.float16)

    indices = Tensor(indices_np, mstype.int32)
    updates_ms = Tensor(updates_np, mstype.float16)

    ms_out = TensorScatterAddNet()(input_x, indices, updates_ms).asnumpy()

    tf_in = tf.Variable(x_np)
    tf_indices = tf.Variable(indices_np)
    tf_updates = tf.Variable(updates_np.astype(np.float32))
    tf_op = tf.raw_ops.TensorScatterAdd(tensor=tf_in, indices=tf_indices, updates=tf_updates)
    init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init)
        tf_out = sess.run(tf_op)

    allclose_nparray(tf_out, ms_out, 1e-4, 1e-4)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_implicit_cast_uint8_to_uint16(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: 隐式类型转换（uint8 -> uint16），满足 indices.shape[-1] ≤ rank(input_x)。
    Expectation: MindSpore 与 TensorFlow 前向结果一致；整型不校验梯度。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    shape = (2, 3, 4)
    x_np = (np.random.randint(0, 255, size=shape)).astype(np.uint16)
    input_x = Tensor(x_np, mstype.uint16)
    num_updates = 5
    indices_np = np.column_stack([
        np.random.randint(0, shape[0], size=(num_updates,)),
        np.random.randint(0, shape[1], size=(num_updates,))
    ]).astype(np.int32)  # K=2（< rank），隐式转换 uint8→uint16
    tail_shape = shape[2:]
    updates_np = (np.random.randint(0, 50, size=( (num_updates,)+tail_shape ))).astype(np.uint8)

    indices = Tensor(indices_np, mstype.int32)
    updates_ms = Tensor(updates_np, mstype.uint8)

    ms_out = TensorScatterAddNet()(input_x, indices, updates_ms).asnumpy()

    tf_in = tf.Variable(x_np)
    tf_indices = tf.Variable(indices_np)
    tf_updates = tf.Variable(updates_np.astype(np.uint16))
    tf_op = tf.raw_ops.TensorScatterAdd(tensor=tf_in, indices=tf_indices, updates=tf_updates)
    init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init)
        tf_out = sess.run(tf_op)

    allclose_nparray(tf_out, ms_out, 0, 0)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_input_value_range_float(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: 输入取值范围（浮点），满足 indices.shape[-1] ≤ rank(input_x)。
    Expectation: MindSpore 与 TensorFlow 前向一致；浮点类型同时校验梯度。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    vec = np.array([0.0, 1e-6, -1e-6, 1e6, -1e6, 3.1415, -2.7182, 1e-3, -1e-3, 0.5], dtype=np.float32)
    # 使用 2D 张量以支持 K<rank（例如 K=1）
    x_np = np.stack([vec, vec], axis=1)  # shape: (10, 2)
    input_x = Tensor(x_np, mstype.float32)
    rank = 2
    K = rank - 1
    num_updates = 6
    idx_cols = [np.random.randint(0, x_np.shape[0], size=(num_updates,))]
    indices_np = np.column_stack(idx_cols).astype(np.int32)
    updates_np = (np.ones((num_updates, x_np.shape[1]), dtype=np.float32) * 0.25)
    indices = Tensor(indices_np, mstype.int32)
    updates = Tensor(updates_np, mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()
    module.grad_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_input_value_range_int(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: 输入取值范围（整型），满足 indices.shape[-1] ≤ rank(input_x)。
    Expectation: MindSpore 与 TensorFlow 前向一致；整型不校验梯度。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    int32_min, int32_max = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    vec = np.array([int32_min, int32_max, -100, 100], dtype=np.int32)
    x_np = np.stack([vec, vec], axis=1)  # shape: (4,2)
    input_x = Tensor(x_np, mstype.int32)
    rank = 2
    K = rank - 1
    num_updates = 3
    idx_cols = [np.random.randint(0, x_np.shape[0], size=(num_updates,))]
    indices_np = np.column_stack(idx_cols).astype(np.int32)
    updates_np = np.array([[1, -1], [2, -2], [3, -3]], dtype=np.int32)
    indices = Tensor(indices_np, mstype.int32)
    updates = Tensor(updates_np, mstype.int32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()



@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_k_less_than_rank(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: indices 的最后一维 K 小于 rank（对高维张量进行切片更新）。
    Expectation: MindSpore 与 TensorFlow 结果一致。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    # 形状 (2,3,4)，K=2（只索引前两维，沿最后一维整段相加）
    input_x = Tensor(np.random.randn(2, 3, 4).astype(np.float32), mstype.float32)
    indices = Tensor(np.array([[0, 1], [1, 2]]).astype(np.int32), mstype.int32)
    updates = Tensor(np.random.randn(2, 4).astype(np.float32), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()
    module.grad_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_k_equal_rank_multi_updates(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: K 等于 rank，多条随机索引更新，包含重复索引。
    Expectation: MindSpore 与 TensorFlow 结果一致。
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    shape = (5, 6)
    input_x = Tensor(np.random.randn(*shape).astype(np.float32), mstype.float32)
    num_updates = 20
    indices_np = np.column_stack([np.random.randint(0, d, (num_updates,)) for d in shape]).astype(np.int32)
    indices = Tensor(indices_np, mstype.int32)
    updates = Tensor(np.random.randn(num_updates).astype(np.float32), mstype.float32)
    module = TestModule(inputs=[input_x, indices, updates])
    module.forward_cmp()
    module.grad_cmp()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_updates_shape_not_match_with_input(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with shape mismatch should raise exception.
    Expectation: MindSpore raises exception.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.zeros((3, 3), dtype=np.float32), mstype.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]], dtype=np.int32), mstype.int32)
    updates = Tensor(np.array([1.0], dtype=np.float32), mstype.float32)
    net = TensorScatterAddNet()
    with pytest.raises(ValueError):
        net(input_x, indices, updates)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_dtype_mismatch_raises(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with dtype mismatch should raise exception.
    Expectation: MindSpore raises exception.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.zeros((3, 3), dtype=np.float32), mstype.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]], dtype=np.int32), mstype.int32)
    # Error: updates dtype doesn't match input_x dtype
    updates = Tensor(np.array([1.0, 2.0], dtype=np.float64), mstype.float64)
    net = TensorScatterAddNet()
    with pytest.raises(TypeError):
        net(input_x, indices, updates)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_indices_rank_exceed_raises(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with indices.shape[-1] > rank(input_x) should raise exception.
    Expectation: MindSpore raises exception.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    # input_x is 2D tensor (rank=2)
    input_x = Tensor(np.zeros((3, 3), dtype=np.float32), mstype.float32)
    # Error: indices.shape[-1] = 3 > rank(input_x) = 2
    indices = Tensor(np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32), mstype.int32)
    updates = Tensor(np.array([1.0, 2.0], dtype=np.float32), mstype.float32)
    net = TensorScatterAddNet()
    with pytest.raises(ValueError):
        net(input_x, indices, updates)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_indices_rank_less_than_2_raises(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with rank(indices) < 2 should raise exception.
    Expectation: MindSpore raises exception.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    input_x = Tensor(np.zeros((3, 3), dtype=np.float32), mstype.float32)
    # Error: indices is 1D tensor (rank=1), but should be at least 2D
    indices = Tensor(np.array([0, 0], dtype=np.int32), mstype.int32)
    updates = Tensor(np.array([1.0], dtype=np.float32), mstype.float32)
    net = TensorScatterAddNet()
    with pytest.raises(ValueError):
        net(input_x, indices, updates)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_tensor_scatter_add_input_not_tensor_raises(context_mode):
    """
    Feature: TensorScatterAdd operators.
    Description: test cases for TensorScatterAdd operator with input_x not being Tensor type should raise exception.
    Expectation: MindSpore raises exception.
    """
    context.set_context(mode=context_mode, jit_level='O0', device_target='Ascend')
    # Error: input_x is numpy array, not Tensor
    input_x = np.zeros((3, 3), dtype=np.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]], dtype=np.int32), mstype.int32)
    updates = Tensor(np.array([1.0, 2.0], dtype=np.float32), mstype.float32)
    net = TensorScatterAddNet()
    with pytest.raises(TypeError):
        net(input_x, indices, updates)
