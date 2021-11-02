import tensorflow as tf
from mindspore import Tensor
from mindspore.common import dtype_to_nptype
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import numpy as np
from ...grad import GradOfFirstInput


@wrap_op
class Split(Cell):
    def __init__(self, axis, output_num):
        super().__init__()
        self.net = op.Split(axis=axis, output_num=output_num)

    def construct(self, input_x):
        return self.net(input_x)


class SplitFactory(OpsFactory):
    def __init__(self, input_shape, output_num=1, axis=0, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype)
        self.axis = axis
        self.output_num = output_num
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        net = Split(axis=self.axis, output_num=self.output_num)
        out = net(input_ms)
        return out

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            output = tf.split(value=self.input_np, num_or_size_splits=self.output_num,
                              axis=self.axis)
            with tf.compat.v1.Session() as sess:
                out_tf = sess.run(output)
        return out_tf

    def grad_mindspore_impl(self):
        self.output_grad_np = []
        out = self.forward_mindspore_impl()
        if self.output_grad_np is None or len(self.output_grad_np) == 0:
            for i in range(self.output_num):
                output_grad_temp = np.random.randn(*out[i].shape).astype(self.dtype)
                self.output_grad_np.append(output_grad_temp)
        input_ms = Tensor(self.input_np)
        output_grad = map(Tensor, self.output_grad_np)
        net = Split(axis=self.axis, output_num=self.output_num)
        grad_net = GradOfFirstInput(net, real_inputs_count=1)
        grad_net.set_train()
        input_grad = grad_net(input_ms, *output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):

        graph = tf.Graph()
        with graph.as_default():
            out = tf.concat(self.output_grad_np, self.axis)
            init = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init)
                out_tf = sess.run(out)
        return out_tf

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        for i in range(self.output_num):
            allclose_nparray(out_tf[i], out_mindspore[i].asnumpy(), self.loss, self.loss)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_tf = self.grad_tensorflow_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)


class SplitMock(SplitFactory):
    def __init__(self, attributes={'axis': 0, 'output_num': 1}, inputs=None, grads=None):
        input_x = inputs[0]
        input_shape = input_x.shape
        self.axis = attributes.get('axis', 1)
        self.output_num = attributes.get('output_num', 1)
        self.ms_type = input_x.dtype

        super().__init__(input_shape=input_shape, output_num=self.output_num, axis=self.axis,
                         dtype=dtype_to_nptype(self.ms_type))
        self.input_np = input_x.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = []
            for grad in grads:
                self.output_grad_np.append(grad.asnumpy())
