import tensorflow as tf
import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class TopK(Cell):
    def __init__(self, sorted, k):
        super().__init__()
        self.op = op.TopK(sorted)
        self.k = k

    def construct(self, input):
        return self.op(input, self.k)


class TopKFactory(OpsFactory):
    def __init__(self, input_shape, k, sorted=False, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.input_np = np.random.rand(*input_shape).astype(dtype)
        self.k = k
        self.sorted = sorted
        if dtype == np.int32:
            self.input_tf = np.random.randn(*input_shape).astype(np.float32)
        else:
            self.input_tf = np.random.randn(*input_shape).astype(dtype)

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = TopK(sorted=self.sorted, k=self.k)
        out = net(input)
        return out[0].asnumpy(), out[1].asnumpy()

    def forward_tensorflow_impl(self):
        topk = tf.nn.top_k(self.input_np, self.k, sorted=self.sorted)
        with tf.compat.v1.Session() as sess:
            result = sess.run(topk)
        return result.values, result.indices

    def grad_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = TopK(sorted=self.sorted, k=self.k)
        grad_net = GradOfFirstInput(net, real_inputs_count=1)
        grad_net.set_train()
        output_grad = map(Tensor, self.output_grad_np)
        out_grad = grad_net(input, *output_grad)
        return out_grad.asnumpy()

    def grad_tensorflow_impl(self):
        input = tf.Variable(self.input_np.astype(np.float32), trainable=True)
        self.output_grad_np = [*self.forward_tensorflow_impl()]
        net = tf.nn.top_k(input, self.k, sorted=self.sorted)
        train_net = tf.gradients(ys=net, xs=[input], grad_ys=self.output_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(train_net)
        return out[0]

    def forward_cmp(self):
        out_tf01, out_tf02 = self.forward_tensorflow_impl()
        out_mindspore01, out_mindspore02 = self.forward_mindspore_impl()
        allclose_nparray(out_tf01, out_mindspore01, self.loss, self.loss)
        allclose_nparray(out_tf02, out_mindspore02, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspores = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspores, self.loss, self.loss)
