import tensorflow as tf
from mindspore.ops import operations as P
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from mindspore import Tensor
from ...meta import OpsFactory
from ...utils import allclose_nparray


class ApplyKerasMomentumNet(Cell):
    def __init__(self, init_var, init_accum, use_locking=False, use_nesterov=False):
        super().__init__()
        self.apply_keras_momentum = P.ApplyKerasMomentum(use_locking, use_nesterov)
        self.var = init_var
        self.accum = init_accum

    def construct(self, lr, grad, momentum):
        out = self.apply_keras_momentum(self.var, self.accum, lr, grad, momentum)
        return out


class ApplyKerasMomentumMock(OpsFactory):
    def __init__(self, attributes={'use_locking': False, 'use_nesterov': False}, inputs=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))

        self.use_locking = attributes.get('use_locking')
        self.use_nesterov = attributes.get('use_nesterov')
        self.var = inputs[0]
        self.accum = inputs[1]
        self.lr = inputs[2]
        self.grad = inputs[3]
        self.momentum = inputs[4]

        tf.compat.v1.resource_variables_enabled()
        self.var_np = inputs[0].asnumpy()
        self.accum_np = inputs[1].asnumpy()
        if isinstance(self.lr, Tensor):
            self.lr_np = inputs[2].asnumpy()
        else:
            self.lr_np = inputs[2]
        self.grad_np = inputs[3].asnumpy()
        if isinstance(self.momentum, Tensor):
            self.momentum_np = inputs[4].asnumpy()
        else:
            self.momentum_np = inputs[4]

    def forward_mindspore_impl(self):
        net = ApplyKerasMomentumNet(self.var,
                                    self.accum,
                                    use_locking=self.use_locking,
                                    use_nesterov=self.use_nesterov)
        out = net(self.lr, self.grad, self.momentum)
        return [out[0].asnumpy(), out[1].asnumpy()]

    def forward_tensorflow_impl(self):
        var_tf = tf.Variable(self.var_np.copy(), use_resource=True)
        accum_tf = tf.Variable(self.accum_np.copy(), use_resource=True)
        if isinstance(self.lr, Tensor):
            lr_tf = tf.Variable(self.lr_np.copy())
        else:
            lr_tf = tf.constant(self.lr_np)
        grad_tf = tf.Variable(self.grad_np.copy())
        if isinstance(self.momentum, Tensor):
            momentum_tf = tf.Variable(self.momentum_np.copy())
        else:
            momentum_tf = tf.constant(self.momentum_np)
        out = tf.raw_ops.ResourceApplyKerasMomentum(var=var_tf.handle,
                                                    accum=accum_tf.handle,
                                                    lr=lr_tf,
                                                    grad=grad_tf,
                                                    momentum=momentum_tf,
                                                    use_locking=self.use_locking,
                                                    use_nesterov=self.use_nesterov,
                                                    name=None)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            sess.run(out)
            var_tf = sess.run(var_tf)
            accum_tf = sess.run(accum_tf)
        return [var_tf, accum_tf]

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        for i in range(len(out_tf)):
            out_tf[i] = out_tf[i].astype(out_mindspore[i].dtype)
            allclose_nparray(out_tf[i], out_mindspore[i], self.loss, self.loss)
