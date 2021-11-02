import tensorflow as tf
import numpy as np
from mindspore.common import dtype_to_nptype
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore.ops import operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllInputs


@wrap_op
class ScatterNd(Cell):
    def __init__(self, shape):
        super().__init__()
        self.scatter_nd = op.ScatterNd()
        self.shape = shape

    def construct(self, indices, update):
        return self.scatter_nd(indices, update, self.shape)


class ScatterNdFactory(OpsFactory):
    def __init__(self, indices_shape, update_shape, shape, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.indices_input_np = np.random.randint(np.min(shape), size=indices_shape).astype(
            np.int32)
        self.update_input_np = np.random.randn(*update_shape).astype(dtype)
        self.shape_input = shape
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        indices_me = Tensor(self.indices_input_np)
        update_me = Tensor(self.update_input_np)
        shape_me = self.shape_input
        net = ScatterNd(shape_me)
        out = net(indices_me, update_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        c_tf = tf.scatter_nd(self.indices_input_np, self.update_input_np, self.shape_input)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(c_tf)
        return out_tf

    def grad_mindspore_impl(self):
        indices_me = Tensor(self.indices_input_np)
        update_me = Tensor(self.update_input_np)
        shape_me = self.shape_input
        net = ScatterNd(shape_me)
        net_grad = GradOfAllInputs(net)
        net_grad.set_train()
        out_grad = net_grad(indices_me, update_me, Tensor(self.output_grad_np))
        return out_grad[1].asnumpy()

    def grad_tensorflow_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
                self.dtype)
        c_tf = tf.gather_nd(self.output_grad_np, self.indices_input_np)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(c_tf)
        return out_tf

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_mindspore, out_tf, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)


class ScatterNdMock(ScatterNdFactory):
    def __init__(self, inputs=None, grads=None):
        input_indices = inputs[0]
        input_updates = inputs[1]

        indices_shape = input_indices.shape
        update_shape = input_updates.shape
        self.shape_input = inputs[2]
        self.ms_type = input_updates.dtype

        super().__init__(indices_shape=indices_shape, update_shape=update_shape,
                         shape=self.shape_input, dtype=dtype_to_nptype(self.ms_type))
        self.indices_input_np = input_indices.asnumpy()
        self.update_input_np = input_updates.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
