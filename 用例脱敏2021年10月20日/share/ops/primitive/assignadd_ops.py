import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
import numpy as np
from mindspore.common.dtype import pytype_to_dtype
from mindspore.common import dtype_to_nptype


@wrap_op
class AssignAdd(Cell):
    def __init__(self, inputdata_init):
        super().__init__()
        self.op = op.AssignAdd()
        self.inputdata = inputdata_init

    def construct(self, inputs):
        return self.op(self.inputdata, inputs)


class AssignAddFactory(OpsFactory):
    def __init__(self, input_shape, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)
        self.input_shape = input_shape
        self.ms_dtype = pytype_to_dtype(dtype)
        self.inputdata_init = Parameter(initializer(1, input_shape, self.ms_dtype),
                                        name="global_step")
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        net = AssignAdd(self.inputdata_init)
        out = net(input_ms)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        tf.compat.v1.disable_eager_execution()
        input_shape = self.input_shape
        x = tf.Variable(np.ones((input_shape), dtype=self.dtype))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.compat.v1.assign_add(x, self.input_np))
        return out

    def grad_mindspore_impl(self):
        input_ms = Tensor(self.input_np)
        out_grad = Tensor(self.output_grad_np)
        net = AssignAdd(self.inputdata_init)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(input_ms, out_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_tensorflow_impl().astype(self.dtype)
        out_grad = np.zeros(self.output_grad_np.shape)
        return out_grad

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard[0], out_mindspore[0], self.loss, self.loss)

    def grad_cmp(self):
        input_grad_tensorflow = self.grad_tensorflow_impl()
        input_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(input_grad_tensorflow, input_grad_mindspore, self.loss, self.loss)


class AssignAddMock(AssignAddFactory):
    def __init__(self, inputs=None, grads=None):
        input_x = inputs[1]
        self.ms_type = input_x.dtype
        self.input_shape = input_x.shape
        super().__init__(input_shape=self.input_shape, dtype=dtype_to_nptype(self.ms_type))
        self.input_np = input_x.asnumpy()
        variable = inputs[0]
        # add Parameter type check to adapt inputs from dump data
        if not isinstance(inputs[0], Parameter):
            variable = Parameter(variable)
        self.inputdata_init = variable
        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
