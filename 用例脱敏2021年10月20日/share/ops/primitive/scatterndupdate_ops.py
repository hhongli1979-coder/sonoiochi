import tensorflow as tf
from mindspore import Tensor
from mindspore.common import dtype_to_nptype
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllParams
import numpy as np
from mindspore.common.parameter import Parameter


@wrap_op
class ScatterNdUpdate(Cell):
    def __init__(self, use_locking, input_param):
        super().__init__()
        if use_locking is None:
            self.op = op.ScatterNdUpdate()
        else:
            self.op = op.ScatterNdUpdate(use_locking)
        self.inputdata = input_param

    def construct(self, indices, update):
        return self.op(self.inputdata, indices, update)


class ScatterNdUpdateFactory(OpsFactory):
    def __init__(self, input_shape, update_shape, indices_shape, use_locking, dtype=np.float32,
                 dtype1=np.float32):
        super().__init__(dtype=dtype)
        if dtype == np.bool_:
            self.update_np = np.random.randint(0, 2, update_shape).astype(np.bool_)
        else:
            self.update_np = np.random.randn(*update_shape).astype(dtype1)
        pro = 1
        for i in indices_shape:
            pro *= i
        self.indices_np = np.arange(pro).reshape(indices_shape).astype(np.int32)
        self.input_shape = input_shape
        self.indices_shape = indices_shape
        self.update_shape = update_shape
        self.dtype = dtype
        self.use_locking = use_locking
        self.input_param = Parameter(Tensor(np.ones((input_shape), dtype=dtype)),
                                     name="global_step")
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        indices_me = Tensor(self.indices_np)
        update_me = Tensor(self.update_np)
        net = ScatterNdUpdate(self.use_locking, self.input_param)
        out = net(indices_me, update_me)
        return out.asnumpy()

    def grad_mindspore_impl(self):
        indices_me = Tensor(self.indices_np)
        update_me = Tensor(self.update_np)
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_tensorflow_impl()
        net = ScatterNdUpdate(self.use_locking, self.input_param)
        grad_net = GradOfAllParams(net)
        grad_net.set_train()
        out = grad_net(indices_me, update_me, Tensor(self.output_grad_np))
        return out[0].asnumpy()

    def forward_tensorflow_impl(self):
        input_tf = tf.Variable(np.ones(self.input_shape), dtype=self.dtype)
        updates = tf.constant(self.update_np)
        indices = tf.constant(self.indices_np)
        op_tf = tf.compat.v1.scatter_nd_update(input_tf, indices, updates)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op_tf)
        return out

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)

    def grad_cmp(self):
        out_me = self.grad_mindspore_impl()
        assert out_me.shape == self.input_shape


class ScatterNdUpdateMock(ScatterNdUpdateFactory):
    def __init__(self, attributes={'use_locking': True}, inputs=None, grads=None):
        input_x = inputs[0]
        input_indices = inputs[1]
        input_updates = inputs[2]

        self.input_shape = input_x.shape
        self.indices_shape = input_indices.shape
        self.update_shape = input_updates.shape
        self.ms_type = input_x.dtype
        upd_dtype = input_updates.dtype
        self.use_locking = attributes.get('use_locking', True)

        super().__init__(input_shape=self.input_shape, update_shape=self.update_shape,
                         indices_shape=self.indices_shape, use_locking=self.use_locking,
                         dtype=dtype_to_nptype(self.ms_type), dtype1=dtype_to_nptype(upd_dtype))
        self.indices_np = input_indices.asnumpy()
        self.update_np = input_updates.asnumpy()
        self.input_param = input_x

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
