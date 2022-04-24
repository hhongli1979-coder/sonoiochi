import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore.nn import Cell
from mindspore.common.tensor import Tensor
from ...utils import allclose_nparray
from ...meta import OpsFactory


class InplaceAdd(Cell):
    def __init__(self, indices):
        super().__init__()
        self.op = op.InplaceAdd(indices)

    def construct(self, input_x, input_v):
        return self.op(input_x, input_v)


class InplaceAddFactory(OpsFactory):
    def __init__(self, inputx_shape, inputv_shape, indices, dtype1=np.float32, dtype2=np.float32):
        super().__init__(dtype=dtype1)
        self.input_x_np = np.random.randn(*inputx_shape).astype(dtype1)
        self.input_v_np = np.random.randn(*inputv_shape).astype(dtype2)
        self.indices = indices
        if isinstance(indices, (int)):
            self.indices_tf = (indices,)
        else:
            self.indices_tf = indices
        self.dtype1 = dtype1
        self.out_grad_np = np.random.randn(*inputx_shape).astype(dtype=dtype1)

    def forward_mindspore_impl(self):
        input_x_me = Tensor(self.input_x_np)
        input_v_me = Tensor(self.input_v_np)
        net = InplaceAdd(self.indices)
        out = net(input_x_me, input_v_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_x = tf.constant(self.input_x_np)
        indices = tf.constant(self.indices_tf)
        input_v = tf.constant(self.input_v_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.raw_ops.InplaceAdd(x=input_x, i=indices, v=input_v))
        return out.astype(self.dtype1)

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
