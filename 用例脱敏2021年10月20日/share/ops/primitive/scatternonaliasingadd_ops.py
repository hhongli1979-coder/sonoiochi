import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore import Parameter
from mindspore.common.tensor import Tensor
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllInputsAndParams


@wrap_op
class ScatterNonAliasingAdd(Cell):

    def __init__(self, input_x_np):
        super().__init__()
        self.op = op.ScatterNonAliasingAdd()
        self.input_x = Parameter(Tensor(input_x_np), name="w1")

    def construct(self, indices, updates):
        return self.op(self.input_x, indices, updates)


class ScatterNonAliasingAddFactory(OpsFactory):

    def __init__(self, inputx_shape, updates_shape, indices, input_x_dtype=np.float32,
                 updates_dtype=np.float32, indices_type=np.int32):
        super().__init__(dtype=input_x_dtype)
        self.input_x_np = np.random.randn(*inputx_shape).astype(input_x_dtype)
        self.updates_np = np.random.randn(*updates_shape).astype(updates_dtype)
        self.indices = np.random.randint(np.min(inputx_shape), size=indices).astype(indices_type)
        self.input_x_dtype = input_x_dtype
        self.out_grad_np = np.random.randn(*inputx_shape).astype(dtype=input_x_dtype)
        if input_x_dtype == np.int32:
            self.input_x_tf = np.random.randn(*inputx_shape).astype(np.float32)
            self.updates_tf = np.random.randn(*updates_shape).astype(np.float32)
        else:
            self.input_x_tf = np.random.randn(*inputx_shape).astype(input_x_dtype)
            self.updates_tf = np.random.randn(*updates_shape).astype(updates_dtype)
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_x_me = Tensor(self.input_x_np)
        updates_me = Tensor(self.updates_np)
        indices = Tensor(self.indices)
        net = ScatterNonAliasingAdd(input_x_me)
        out = net(indices, updates_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_x = tf.constant(self.input_x_np)
        indices = tf.constant(self.indices)
        updates = tf.constant(self.updates_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(
                tf.raw_ops.ScatterNdNonAliasingAdd(input=input_x, indices=indices, updates=updates))
        return out.astype(self.input_x_dtype)

    def grad_mindspore_impl(self):
        input_x_me = self.input_x_np
        updates_me = Tensor(self.updates_np)
        indices = Tensor(self.indices)
        net = ScatterNonAliasingAdd(input_x_me)
        grad_net = GradOfAllInputsAndParams(net)
        grad_net.set_train()
        input_grad = grad_net(indices, updates_me, Tensor(self.out_grad_np))
        return input_grad[1][0].asnumpy()

    def grad_tensorflow_impl_1(self):
        self.output_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
            np.float32)
        c_tf = tf.gather_nd(self.output_grad_np, self.indices)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(c_tf)
        return out_tf

    def grad_tensorflow_impl(self):
        input_x = tf.Variable(self.input_x_tf)
        updates = tf.Variable(self.updates_tf)
        indices = tf.Variable(self.indices)
        self.out_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
            self.input_x_dtype)
        net = tf.raw_ops.ScatterNdNonAliasingAdd(input=input_x, indices=indices, updates=updates)
        train_net = tf.gradients(ys=net, xs=input_x, grad_ys=self.out_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(train_net)
        return out_tf[0]

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_tensorflow = self.grad_tensorflow_impl()
        out_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_grad_tensorflow, out_grad_mindspore, self.loss, self.loss)
