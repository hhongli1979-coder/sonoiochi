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

import mindspore.context as context
context.set_context( device_target="Ascend",device_id=4)
tf.compat.v1.disable_eager_execution()



# class MyApplyRMSProp(Cell):
#     def __init__(self,var,ms,mom,indices,axis = 0):
#         super().__init__()
#         self.unique = P.Unique()
#         self.gather = P.Gather()
#         self.apply_rms_prop = P.ApplyGradientDescent()
#         self.axis = axis
#         unique_indices, _ = self.unique(indices)
#         self.var = Parameter(self.gather(var,unique_indices,self.axis),name='var')
#         self.ms = Parameter(self.gather(ms,unique_indices,self.axis),name='ms')
#         self.mom = Parameter(self.gather(mom,unique_indices,self.axis),name='mom')
#     def construct(self, lr,grad,epsilon,momentum,rho):
#         return self.apply_rms_prop(self.var,self.ms,self.mom,lr,grad,epsilon,momentum,rho)
#
#
# class ApplyRmsPropDynamicShapeFactory(MetaFactory):
#     def __init__(self,var_np,ms_np,mom_np,lr,grad,epsilon,momentum,
#                                         rho,indice_np,loss = 0.0001):
#         super().__init__()
#         self.var = var_np
#         self.ms = ms_np
#         self.mom = mom_np
#         self.lr = lr
#         self.grad = grad
#         self.epsilon = epsilon
#         self.momentum = momentum
#         self.rho = rho
#
#         self.indices_np = indice_np
#         self.loss = loss
#
#         unique_indices,_ = tf.unique(self.indices_np)
#
#         self.var_tf = tf.Variable(tf.gather(self.var,unique_indices,0),validate_shape=False)
#         self.ms_tf = tf.Variable(tf.gather(self.ms, unique_indices, 0), validate_shape=False)
#         self.mom_tf = tf.Variable(tf.gather(self.mom, unique_indices, 0), validate_shape=False)
#         self.grad_tf = tf.constant(tf.gather(self.grad,unique_indices,0))
#         self.lr_tf = tf.constant(self.lr)
#         self.epsilona_tf = tf.constant(self.epsilon)
#         self.momentum_tf = tf.constant(self.momentum)
#         self.rho_tf = tf.constant(self.rho)
#
#     def forward_tensorflow_impl(self):
#         out = tf.raw_ops.ApplyRMSProp(self.var_tf,self.ms_tf,self.mom_tf,self.lr_tf,self.rho_tf,
#                                       self.momentum_tf,self.epsilona_tf,self.grad_tf)
#         # def apply_rms_prop(var, ms, mom, lr, rho, momentum, epsilon, grad, use_locking=False, name=None):
#         init = tf.compat.v1.global_variables_initializer()
#         with tf.compat.v1.Session() as sess:
#             sess.run(init)
#             out_tf = sess.run(out)
#             return out_tf
#     def forward_mindspore_impl(self):
#
#         ms_net = MyApplyRMSProp(Tensor(self.var),Tensor(self.ms),Tensor(self.mom),Tensor(self.indices_np))
#         out_ms = ms_net(self.lr,Tensor(self.grad),self.epsilon,self.momentum,self.rho)
#         return out_ms
#     def forward_cmp(self):
#         out_tf = self.forward_tensorflow_impl()
#         out_ms = self.forward_mindspore_impl()
#         allclose_nparray(out_tf,out_ms.asnumpy(),self.loss,self.loss)


class MyApplyRMSProp(Cell):
    def __init__(self,var_shape,var_dtype,mean_square_shape,mean_square_dtype,moment_shape,moment_dtype,use_locking):
        super().__init__()
        self.var = Parameter(initializer(1, var_shape, var_dtype), name="var")
        self.mean_square = Parameter(initializer(1, mean_square_shape, mean_square_dtype), name="ms")
        self.moment = Parameter(initializer(1, moment_shape, moment_dtype), name="mom")
        # self.var = Parameter(Tensor(np.ones(var_shape).astype(np.float32)),name='var')
        # self.mean_square = Tensor(np.ones(mean_square_shape).astype(np.float32))
        #
        # self.moment = Tensor(np.ones(moment_shape).astype(np.float32))

        self.use_locking = use_locking
        self.ApplyRMSProp = op.ApplyRMSProp()
    def construct(self, lr,decay,momentum,epsilon,grad):

        return self.ApplyRMSProp(self.var,self.mean_square,self.moment,lr,grad,epsilon,momentum,decay)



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

        self.lr = lr
        self.decay = decay
        self.momentum = momentum
        self.epsilon = epsilon
        self.use_locking = use_locking

    def forward_mindspore_impl(self):
        ApplyRNSProp = MyApplyRMSProp(self.var_shape,self.var_dtype,
                                        self.mean_square_shape,self.mean_square_dtype,
                                        self.moment_shape,self.moment_dtype,
                                        self.use_locking)
        lr = Tensor([self.lr],mindspore.float32)
        decay = Tensor([self.decay],mindspore.float32)
        momentum = Tensor([self.momentum],mindspore.float32)
        epsilon = Tensor([self.epsilon],mindspore.float32)
        grad = Tensor(np.ones(self.grad_shape),self.var_dtype)

        out = ApplyRNSProp(self.lr,self.decay,self.momentum,self.epsilon,grad)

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
