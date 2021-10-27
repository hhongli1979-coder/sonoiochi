from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
import numpy as np
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore.common.dtype import pytype_to_dtype
import mindspore
tf.compat.v1.disable_eager_execution()

class MyApplyRMSProp(Cell):
    def __init__(self,var_shape,var_dtype,mean_square_shape,mean_square_dtype,moment_shape,moment_dtype,grad_shape,grad_dtype,use_locking):
        super().__init__()
        self.var = Parameter(initializer(1, var_shape, var_dtype), name="var")
        self.mean_square = Parameter(initializer(1, mean_square_shape, mean_square_dtype), name="ms")
        self.moment = Parameter(initializer(1, moment_shape, moment_dtype), name="mom")
        self.grad = Parameter(initializer(1, grad_shape, grad_dtype), name="grad")
        # self.var = Parameter(initializer(1, var_shape, var_dtype), name="var")
        # self.mean_square = Parameter(initializer(1, mean_square_shape, mean_square_dtype), name="mean_square")
        # self.moment = Parameter(initializer(1, moment_shape, moment_dtype), name="moment")
        # self.grad = Parameter(initializer(1, grad_shape,grad_dtype), name="grad")
        self.use_locking = use_locking
        self.ApplyRMSProp = op.ApplyRMSProp()
    def construct(self, lr,decay,momentum,epsilon):

        return self.ApplyRMSProp(self.var,self.mean_square,self.moment,lr,self.grad,decay,momentum,epsilon)



class ApplyRMSPropFactory(OpsFactory):
    def __init__(self, var_shape, mean_square_shape,moment_shape, grad_shape,use_locking,lr,decay,momentum,epsilon
        ,dtype1=np.float32, dtype2=np.float32,
            dtype3=np.float32, dtype4=np.float32):
        super().__init__(dtype=dtype1)
        self.var_shape = var_shape
        self.mean_square_shape = mean_square_shape
        self.moment_shape = moment_shape
        self.grad_shape = grad_shape

        self.var_dtype = pytype_to_dtype(dtype1)
        self.mean_square_dtype = pytype_to_dtype(dtype2)
        self.moment_dtype = pytype_to_dtype(dtype3)
        self.grad_dtype = pytype_to_dtype(dtype4)

        self.var = tf.Variable(tf.ones(self.var_shape),dtype=dtype1)
        self.mean_square = tf.Variable(tf.ones(self.mean_square_shape),dtype=dtype2)
        self.moment = tf.Variable(tf.ones(self.moment_shape),dtype=dtype3)
        self.grad = tf.constant(np.ones(self.grad_shape),dtype=dtype4)

        # self.var_np = np.ones(var_shape).astype(dtype1)
        # self.mean_square_np = np.random.randint(1, 3, size=mean_square_shape).astype(dtype2) * 0.1
        # self.moment_np = np.random.randint(1, 3, size=moment_shape).astype(dtype3) * 0.1
        # self.grad_np = np.random.randint(1, 3, size=grad_shape).astype(dtype4) * 0.1
        self.lr = lr
        self.decay = decay
        self.momentum = momentum
        self.epsilon = epsilon
        self.use_locking = use_locking

    def forward_mindspore_impl(self):
        ApplyRNSProp = MyApplyRMSProp(self.var_shape,self.var_dtype,
                                        self.mean_square_shape,self.mean_square_dtype,
                                        self.moment_shape,self.moment_dtype,
                                        self.grad_shape,self.grad_dtype,
                                        self.use_locking)
        out = ApplyRNSProp(self.lr,self.decay,self.momentum,self.epsilon)

        return out[0].asnumpy()

    def forward_tensorflow_impl(self):

        init = tf.compat.v1.global_variables_initializer()

        # def apply_rms_prop(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking=False, name=None):
        op = tf.raw_ops.ApplyRMSProp(var=self.var, ms=self.mean_square, mom=self.moment,
                                     lr=self.lr, rho=self.decay, momentum=self.momentum,
                                     epsilon=self.epsilon, grad=self.grad, use_locking=self.use_locking)

        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out = sess.run(op)
        return out[0]

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_me, self.loss, self.loss)
