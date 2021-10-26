import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...utils import tensor_to_numpy
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


@wrap_op
class GatherNd(Cell):
    def __init__(self):
        super().__init__()
        self.gather_nd = op.GatherNd()

    def construct(self, input_x, indices):
        return self.gather_nd(input_x, indices)


class GatherNdFactory(OpsFactory):
    def __init__(self, param_input_shape, indeices_input_shape, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.dtype = dtype
        self.param_input_np = np.random.randn(*param_input_shape).astype(dtype)
        self.indeices_input_np = np.random.randint(np.min(param_input_shape),
                                                   size=indeices_input_shape).astype(np.int32)
        self.out_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(dtype)

    def forward_mindspore_impl(self):
        left_input = Tensor(self.param_input_np)
        right_input = Tensor(self.indeices_input_np)
        net = GatherNd()
        out = net(left_input, right_input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        c_tf = tf.gather_nd(self.param_input_np.astype(np.float32), self.indeices_input_np)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(c_tf)
        return out_tf.astype(self.dtype)

    def grad_mindspore_impl(self):
        input_me = Tensor(self.param_input_np)
        indeices_me = Tensor(self.indeices_input_np)
        out_grad_me = Tensor(self.out_grad_np)
        net = GatherNd()
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        out_grad = grad_net(input_me, indeices_me, out_grad_me)
        return out_grad.asnumpy()

    def grad_tensorflow_impl(self):
        c_tf = tf.scatter_nd(self.indeices_input_np, self.out_grad_np.astype(np.float32),\
        self.param_input_np.shape)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(c_tf)
        return out_tf.astype(self.dtype)

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tf = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)


class GatherNdMock(GatherNdFactory):
    def __init__(self, inputs=None, grads=None):
        input_x = tensor_to_numpy(inputs[0])
        indices = tensor_to_numpy(inputs[1])
        param_input_shape = input_x.shape
        dtype = input_x.dtype
        indices_input_shape = indices.shape
        GatherNdFactory.__init__(self, param_input_shape, indices_input_shape, dtype=dtype)
        self.param_input_np = input_x
        self.indeices_input_np = indices
        if grads is not None:
            self.out_grad_np = grads[0]
