import tensorflow as tf
from mindspore import Tensor
import mindspore.nn as nn
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import numpy as np


class MatrixDiagPart(nn.MatrixDiagPart):
    def __init__(self):
        super().__init__()


class MatrixDiagPartFactory(OpsFactory):
    def __init__(self, x_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.x_np = np.random.uniform(low=-1.0, high=1.0, size=x_shape).astype(dtype)

    def forward_mindspore_impl(self):
        x_me = Tensor(self.x_np)
        net = MatrixDiagPart()
        out = net(x_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.constant(self.x_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.linalg.diag_part(x))
        return out

    def forward_cmp(self):
        out_pytorch = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_pytorch, out_mindspore, self.loss, self.loss, equal_nan=True)
