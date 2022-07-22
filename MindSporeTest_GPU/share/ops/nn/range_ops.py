from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from mindspore.nn import Cell
from mindspore import nn
import tensorflow as tf
import numpy as np
from ...grad import GradOfAllInputs
from mindspore import Tensor
tf.compat.v1.disable_eager_execution()



class Range(Cell):
    def __init__(self, start, limit=None, delta=1):
        super().__init__()
        self.op = nn.Range(start, limit, delta)

    def construct(self):
        return self.op()


class RangeFactory(OpsFactory):
    def __init__(self, start, limit=None, delta=1, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.start = start
        self.limit = limit
        self.delta = delta
        self.output_grad_np = None

    def forward_mindspore_impl(self):
        net = Range(self.start, self.limit, self.delta)
        out = net()
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        out = tf.range(self.start, self.limit, self.delta)
        sess = tf.compat.v1.Session()
        sess.run(tf.compat.v1.global_variables_initializer())
        return sess.run(out)

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_np = self.forward_tensorflow_impl()
        allclose_nparray(out_np, out_me, self.loss, self.loss)

    def grad_cmp(self):
        output_grad = Tensor(self.forward_tensorflow_impl())
        net = Range(self.start, self.limit, self.delta)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        grad_out = grad_net(output_grad)
        assert grad_out == ()
