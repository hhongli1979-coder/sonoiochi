
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
import numpy as np
from mindspore.common.dtype import pytype_to_dtype


@wrap_op
class AssignSub(Cell):
    def __init__(self, inputdata_init):
        super().__init__()
        self.op = op.AssignSub()
        self.inputdata = inputdata_init

    def construct(self, input):
        return self.op(self.inputdata, input)


class AssignSubFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.input_shape = input_shape
        self.ms_dtype = pytype_to_dtype(dtype)
        self.inputdata_init = Parameter(initializer(1, input_shape, self.ms_dtype),
                                        name="global_step")

    def forward_mindspore_impl(self):
        input = Tensor(self.input_np)
        net = AssignSub(self.inputdata_init)
        out = net(input)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(np.ones((self.input_shape), dtype=self.dtype))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.compat.v1.assign_sub(x, self.input_np))
        return out

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard[0], out_mindspore[0], self.loss, self.loss)
