import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import numpy as np
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore.common.dtype import pytype_to_dtype


@wrap_op
class ScatterDiv(Cell):
    def __init__(self, input_shape, input_dtype, use_locking):
        super().__init__()
        self.op = op.ScatterDiv(use_locking)
        self.inputdata = Parameter(initializer(1, input_shape, input_dtype), name="input")

    def construct(self, indices, update):
        return self.op(self.inputdata, indices, update)


class ScatterDivFactory(OpsFactory):
    def __init__(self, input_shape, indices_shape, update_shape, index_max, use_locking=False,
                 dtype1=np.float32, dtype2=np.int32, dtype3=np.float32):
        super().__init__(dtype=dtype1)
        self.input_shape = input_shape
        self.input_dtype = pytype_to_dtype(dtype1)
        self.input_np = np.ones(input_shape).astype(dtype1)
        self.update_np = np.random.randint(1, 1000, size=update_shape).astype(dtype3)
        self.indices_np = np.random.randint(index_max, size=indices_shape).astype(dtype2)
        self.use_locking = use_locking

    def forward_mindspore_impl(self):
        input_me = Tensor(self.indices_np)
        indices_me = Tensor(self.indices_np)
        update_me = Tensor(self.update_np)
        net = ScatterDiv(self.input_shape, self.input_dtype, self.use_locking)
        out = net(indices_me, update_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input = tf.Variable(self.input_np)
        updates = tf.constant(self.update_np)
        indices = tf.constant(self.indices_np)
        op = tf.compat.v1.scatter_div(input, indices, updates, self.use_locking)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op)
        return out

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
