from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...grad import GradOfFirstInput
from ...meta import OpsFactory
import numpy as np
import tensorflow as tf


class Diag(Cell):
    def __init__(self):
        super().__init__()
        self.diag = op.Diag()

    def construct(self, input):
        return self.diag(input)


class DiagFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.input = Tensor(self.input_np)
        self.out_grad_np = None

    def forward_mindspore_impl(self):
        net = Diag()
        out = net(self.input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            if self.dtype == np.float16:
                input = tf.Variable(self.input_np.astype(np.float32), trainable=True)
            else:
                input = tf.Variable(self.input_np, trainable=True)
            out_tf = tf.linalg.tensor_diag(input)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out = sess.run(out_tf)
        if self.dtype == np.float16:
            return out.astype(self.dtype)
        else:
            return out

    def grad_mindspore_impl(self):
        output_grad = Tensor(self.out_grad_np)
        net = Diag()
        grad_net = GradOfFirstInput(net)
        input_grad = grad_net(self.input, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            if self.dtype == np.float16 or np.int32 or np.int64:
                input = tf.Variable(self.input_np.astype(np.float32), trainable=True)
                out_tf = tf.linalg.tensor_diag(input)
                self.shape = tuple(out_tf.shape)
                self.out_grad_np = np.random.randn(*self.shape).astype(self.dtype)
                dx = tf.gradients(ys=out_tf, xs=tf.compat.v1.trainable_variables(),
                                  grad_ys=self.out_grad_np.astype(np.float32))
            else:
                input = tf.Variable(self.input_np, trainable=True)
                out_tf = tf.linalg.tensor_diag(input)
                self.shape = tuple(out_tf.shape)
                self.out_grad_np = np.random.randn(*self.shape).astype(self.dtype)
                dx = tf.gradients(ys=out_tf, xs=tf.compat.v1.trainable_variables(), grad_ys=self.out_grad_np)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out = sess.run(dx)
        if self.dtype == np.float16 or np.int32 or np.int64:
            return out[0].astype(self.dtype)
        else:
            return out

    def forward_cmp(self):
        out_tensorfow = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tensorfow, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_tensorflow = self.grad_tensorflow_impl()
        out_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_grad_tensorflow, out_grad_mindspore, self.loss, self.loss)
