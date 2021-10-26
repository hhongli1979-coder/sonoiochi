import tensorflow as tf
import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfAllInputs
import mindspore.ops as ops


@wrap_op
class DivNoNan(Cell):
    def __init__(self):
        super().__init__()
        self.divnonan = ops.DivNoNan()

    def construct(self, inputx, inputy):
        x = self.divnonan(inputx, inputy)
        return x


class DivNoNanFactory(OpsFactory):
    def __init__(self, inputx_shape, inputy_shape, dtypex=np.float32, dtypey=np.float32):
        super().__init__(dtype=dtypex)
        self.inputx = np.random.randn(*inputx_shape).astype(dtypex)
        self.inputy = np.random.randint(-100, 100, inputy_shape).astype(dtypey)
        self.dtypex = dtypex
        self.dtypey = dtypey
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        inputx_ms = Tensor(self.inputx)
        inputy_ms = Tensor(self.inputy)
        net = DivNoNan()
        out = net(inputx_ms, inputy_ms)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            output_tf = tf.raw_ops.DivNoNan(x=self.inputx.astype(np.float32),
                                            y=self.inputy.astype(np.float32))
            with tf.compat.v1.Session() as sess:
                sess.run(output_tf)
                out_tf = output_tf.eval()
        return out_tf.astype(self.dtype)

    def grad_mindspore_impl(self):
        inputx_ms = Tensor(self.inputx)
        inputy_ms = Tensor(self.inputy)
        net_me = GradOfAllInputs(DivNoNan())
        net_me.set_train()
        output = net_me(inputx_ms, inputy_ms, Tensor(self.output_grad_np))
        return output[0].asnumpy(), output[1].asnumpy()

    def grad_tensorflow_impl(self):
        self.output_grad_np = np.random.rand(*self.forward_tensorflow_impl().shape).astype(
            self.dtype)
        graph = tf.Graph()
        with graph.as_default():
            grad_ys = self.output_grad_np.astype(np.float32)
            inputx = tf.Variable(self.inputx.astype(np.float32), trainable=True)
            inputy = tf.Variable(self.inputy.astype(np.float32), trainable=True)
            out = tf.raw_ops.DivNoNan(x=inputx, y=inputy)
            dx = tf.gradients(ys=out, xs=[inputx, inputy], grad_ys=grad_ys)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out_tf = sess.run(dx)
        return out_tf[0].astype(self.dtypex), out_tf[1].astype(self.dtypey)

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        np.allclose(out_mindspore, out_tf, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf_a, input_grad_tf_b = self.grad_tensorflow_impl()
        input_grad_mindspore_a, input_grad_mindspore_b = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf_a, input_grad_mindspore_a, self.loss, self.loss)
        allclose_nparray(input_grad_tf_b, input_grad_mindspore_b, self.loss, self.loss)
