from ...utils import wrap_op
from ...utils import allclose_nparray
from ...meta import OpsFactory
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
import numpy as np
from mindspore.common.parameter import Parameter


@wrap_op
class ScatterNdSub(Cell):
    def __init__(self, input_data, use_locking):
        super().__init__()
        self.op = op.ScatterNdSub(use_locking)
        self.input_data = input_data

    def construct(self, indices, update):
        return self.op(self.input_data, indices, update)


class ScatterNdSubFactory(OpsFactory):
    def __init__(self, input_shape, indices_shape, update_shape,
                 index_max, use_locking=False,
                 input_low=0, input_high=1000, update_low=0, update_high=1000,
                 dtype1=np.float32, dtype2=np.int32, dtype3=np.float32):
        super().__init__(dtype=dtype1)
        self.input_np = np.random.randint(low=input_low,
                                          high=input_high, size=input_shape).astype(dtype1)
        self.update_np = np.random.randint(low=update_low,
                                           high=update_high, size=update_shape).astype(dtype3)
        self.indices_np = np.random.randint(index_max,
                                            size=indices_shape).astype(dtype2)
        self.use_locking = use_locking

    def forward_mindspore_impl(self):
        input_data = Parameter(Tensor(self.input_np), name="input")
        indices_me = Tensor(self.indices_np)
        update_me = Tensor(self.update_np)
        net = ScatterNdSub(input_data, self.use_locking)
        out = net(indices_me, update_me)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        input_data = tf.Variable(self.input_np)
        updates = tf.constant(self.update_np)
        indices = tf.constant(self.indices_np)
        output = tf.compat.v1.scatter_nd_sub(input_data, indices, updates, self.use_locking)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(output)
        return out_tf

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
