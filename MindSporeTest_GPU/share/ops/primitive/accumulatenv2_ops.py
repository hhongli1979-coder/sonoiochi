import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfAllInputs


class AccumulateNV2(Cell):
    def __init__(self):
        super().__init__()
        self.accumulatenv2 = op.AccumulateNV2()

    def construct(self, *inputs):
        return self.accumulatenv2(inputs)


class AccumulateNV2Factory(OpsFactory):
    def __init__(self, input_shape, n, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.inputs = np.random.uniform(low=0, high=50, size=input_shape).astype(dtype)
        self.n = n
        self.out_grad_np = None
        self.shape = input_shape

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            inputs = tf.Variable(self.inputs.astype(np.float32))
            op = tf.raw_ops.AccumulateNV2(inputs=[inputs] * self.n, shape=self.shape)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                output = sess.run(op)
        return output.astype(self.dtype)

    def forward_mindspore_impl(self):
        net = AccumulateNV2()
        input_list = []
        for i in range(self.n):
            input_list.append(Tensor(self.inputs))
        output = net(*input_list)
        return output.asnumpy()

    def grad_mindspore_impl(self):
        input_me_list = []
        for i in range(self.n):
            input_me_list.append(Tensor(self.inputs))
        out_grad = Tensor(self.out_grad_np)
        net = AccumulateNV2()
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        input_grad = grad_net(*input_me_list, out_grad)
        return input_grad

    def grad_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            x = tf.Variable(self.inputs.astype(np.float32))
            x_list = []
            for i in range(self.n):
                x_list.append(x)
            self.out_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
                self.dtype)
            net = tf.raw_ops.AccumulateNV2(inputs=[x], shape=self.shape)
            grad_net = tf.gradients(ys=net, xs=x_list, grad_ys=self.out_grad_np.astype(np.float32))
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                out = sess.run(grad_net)
        return out

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_me = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_tf = self.grad_tensorflow_impl()
        out_grad_mindspore = self.grad_mindspore_impl()
        for i in range(self.n):
            allclose_nparray(out_grad_tf[i].astype(self.dtype), out_grad_mindspore[i].asnumpy(),
                             self.loss, self.loss)
