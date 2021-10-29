import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore.common import dtype_to_nptype
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class Slice(Cell):
    def __init__(self, begin, size):
        super().__init__()
        self.slice = op.Slice()
        self.begin = begin
        self.size = size

    def construct(self, input_shape):
        x = self.slice(input_shape, self.begin, self.size)
        return x


class SliceFactory(OpsFactory):
    def __init__(self, input_shape, begin, size, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.begin = begin
        self.size = size
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_me = Tensor(self.input_np)
        net = Slice(self.begin, self.size)
        out = net(input_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            output = tf.slice(self.input_np.astype(np.float32), self.begin,
                                 self.size)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out_tf = sess.run(output)
        return out_tf.astype(self.dtype)

    def grad_mindspore_impl(self):
        slice_net = Slice(self.begin, self.size)
        slice_grad = GradOfFirstInput(slice_net)
        slice_grad.set_train()
        out_grad = slice_grad(Tensor(self.input_np),
                              Tensor(self.output_grad_np))
        return out_grad.asnumpy()

    def grad_tensorflow_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = np.random.randn(
                *self.forward_tensorflow_impl().shape).astype(self.dtype)
        graph = tf.Graph()
        with graph.as_default():
            input_data = tf.Variable(self.input_np.astype(np.float32),
                                        trainable=True)
            out = tf.slice(input_data, self.begin, self.size)
            dx = tf.gradients(out, [input_data],
                                 grad_ys=self.output_grad_np.astype(np.float32))[0]
            init = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init)
                out_grad = sess.run(dx)
        return out_grad.astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_mindspore,
                         self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)


class SliceMock(SliceFactory):
    def __init__(self, inputs=None, grads=None):
        input_x = inputs[0]
        self.begin = inputs[1]
        self.size = inputs[2]
        input_shape = input_x.shape
        self.ms_type = input_x.dtype

        super().__init__(input_shape=input_shape, begin=self.begin, size=self.size,
                         dtype=dtype_to_nptype(self.ms_type))
        self.input_np = input_x.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
