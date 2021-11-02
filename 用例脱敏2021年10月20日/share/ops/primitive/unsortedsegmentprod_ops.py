import tensorflow as tf
from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
import numpy as np


@wrap_op
class UnsortedSegmentProd(Cell):
    def __init__(self, num_segments):
        super().__init__()
        self.op = op.UnsortedSegmentProd()
        self.num_segments = num_segments

    def construct(self, inputa, segment_ids):
        return self.op(inputa, segment_ids, self.num_segments)


class UnsortedSegmentProdFactory(OpsFactory):
    def __init__(self, input_shape, segment_ids, num_segments, dtype1=np.float32, dtype2=np.int32):
        super().__init__(dtype=dtype1)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype1)
        self.segment_ids = np.array(segment_ids).astype(dtype2)
        self.num_segments = num_segments
        self.out_grad_np = None
        self.dtype1 = dtype1
        self.dtype2 = dtype2

    def forward_mindspore_impl(self):
        inputa = Tensor(self.input_np)
        segments = Tensor(self.segment_ids)
        net = UnsortedSegmentProd(self.num_segments)
        out = net(inputa, segments)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        x = tf.Variable(self.input_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(tf.raw_ops.UnsortedSegmentProd(data=x, segment_ids=self.segment_ids,
                                                          num_segments=self.num_segments))
        return out.astype(self.dtype1)

    def grad_mindspore_impl(self):
        inputa = Tensor(self.input_np)
        segments = Tensor(self.segment_ids)
        out_grad = Tensor(self.out_grad_np)
        net = UnsortedSegmentProd(self.num_segments)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(inputa, segments, out_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        x = tf.Variable(self.input_np)
        segments = tf.constant(self.segment_ids)
        self.out_grad_np = np.random.randn(*self.forward_tensorflow_impl().shape).astype(
            self.dtype1)
        net = tf.raw_ops.UnsortedSegmentProd(data=x, segment_ids=segments,
                                             num_segments=self.num_segments)
        train_net = tf.gradients(ys=net, xs=[x], grad_ys=self.out_grad_np)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(train_net)
        return out_tf[0]

    def forward_cmp(self):
        out_standard = self.forward_tensorflow_impl()
        out_mindspore = self.forward_mindspore_impl()
        allclose_nparray(out_standard, out_mindspore, self.loss, self.loss)

    def grad_cmp(self):
        out_grad_tensorflow = self.grad_tensorflow_impl()
        out_grad_mindspore = self.grad_mindspore_impl()
        allclose_nparray(out_grad_tensorflow, out_grad_mindspore, self.loss, self.loss)
