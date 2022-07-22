import tensorflow as tf
from mindspore import Tensor
import mindspore.nn as nn
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import numpy as np


class MatrixSetDiag(nn.MatrixSetDiag):
    def __init__(self):
        super().__init__()


class MatrixSetDiagFactory(OpsFactory):
    def __init__(self, x_shape, diagonal_shape, dtype1=np.float32, dtype2=np.float32):
        super().__init__(dtype=dtype1)
        self.x_np = np.random.randn(*x_shape).astype(dtype1)
        self.diagonal_np = np.random.randn(*diagonal_shape).astype(dtype2)

    def forward_mindspore_impl(self):
        x_me = Tensor(self.x_np)
        diagonal_me = Tensor(self.diagonal_np)
        net = MatrixSetDiag()
        out = net(x_me, diagonal_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.constant(self.x_np)
        diagonal = tf.constant(self.diagonal_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.linalg.set_diag(x, diagonal))
        return out

    def forward_cmp(self):
        out_pytorch = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss, equal_nan=True)
