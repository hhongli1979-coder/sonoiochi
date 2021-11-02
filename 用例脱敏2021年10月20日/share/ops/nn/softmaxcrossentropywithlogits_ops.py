import torch
import tensorflow as tf
import numpy as np
from mindspore.common import dtype_to_nptype
from mindspore.common.tensor import Tensor
import mindspore.nn as nn
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...meta import OpsFactory
from ...grad import GradOfFirstInput
tf.compat.v1.disable_eager_execution()


@wrap_op
class SoftmaxCrossEntropyWithLogits(nn.SoftmaxCrossEntropyWithLogits):
    def __init__(self, sparse=False, reduction='none'):
        super().__init__(sparse, reduction)


class SoftmaxCrossEntropyWithLogitsFactory(OpsFactory):
    def __init__(self, input_shape, reduction='none', sparse=False, dtype=np.float16):
        super().__init__(dtype=dtype)
        self.logits = np.random.randn(*input_shape).astype(dtype)
        self.sparse = sparse
        self.num_classed = input_shape[-1]
        self.target = np.random.randint(low=0, high=self.num_classed, size=input_shape[0])
        self.labels = torch.nn.functional.one_hot(torch.from_numpy(self.target),
                                                  num_classes=self.num_classed).numpy()
        self.output_grad_np = np.random.randn(input_shape[0]).astype(dtype)
        self.reduction = reduction
        if reduction == "none":
            self.tf_reduction = tf.compat.v1.losses.Reduction.NONE
        elif reduction == "mean":
            self.output_grad_np = np.random.randn(1).astype(dtype)
            self.tf_reduction = tf.compat.v1.losses.Reduction.MEAN
        else:
            self.output_grad_np = np.random.randn(1).astype(dtype)
            self.tf_reduction = tf.compat.v1.losses.Reduction.SUM

    def forward_mindspore_impl(self):
        if self.sparse:
            labels = Tensor(self.target.astype(np.int32))
        else:
            labels = Tensor(self.labels.astype(self.dtype))
        logits = Tensor(self.logits)

        net = SoftmaxCrossEntropyWithLogits(sparse=self.sparse, reduction=self.reduction)
        out = net(logits, labels)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        if self.sparse:
            labels = tf.Variable(self.target.astype(np.int32))
        else:
            labels = tf.Variable(self.labels.astype(np.float32))
        logits = tf.Variable(self.logits.astype(np.float32))

        if self.sparse:
            loss = tf.compat.v1.losses.sparse_softmax_cross_entropy(labels=labels, logits=logits,
                                                          reduction=self.tf_reduction)
        else:
            loss = tf.compat.v1.losses.softmax_cross_entropy(onehot_labels=labels, logits=logits,
                                                             reduction=self.tf_reduction)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(loss)
        return out

    def grad_mindspore_impl(self):
        if self.sparse:
            labels = Tensor(self.target.astype(np.int32))
        else:
            labels = Tensor(self.labels.astype(self.dtype))
        logits = Tensor(self.logits)
        output_grad = Tensor(self.output_grad_np.copy())

        net = SoftmaxCrossEntropyWithLogits(sparse=self.sparse, reduction=self.reduction)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(logits, labels, output_grad)
        return input_grad.asnumpy()

    def grad_tensorflow_impl(self):
        if self.sparse:
            labels = tf.Variable(self.target.astype(np.int32))
        else:
            labels = tf.Variable(self.labels.astype(np.float32))
        logits = tf.Variable(self.logits.astype(np.float32))
        output_grad = tf.Variable(self.output_grad_np.copy().astype(np.float32))

        if self.sparse:
            loss = tf.compat.v1.losses.sparse_softmax_cross_entropy(labels=labels, logits=logits,
                                                          reduction=self.tf_reduction)
        else:
            loss = tf.compat.v1.losses.softmax_cross_entropy(onehot_labels=labels, logits=logits,
                                                             reduction=self.tf_reduction)
        grad_net = tf.gradients(ys=loss, xs=[logits], grad_ys=output_grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(grad_net)
        return out[0]

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(data_expected=out_tf, data_me=out_mindspore,
                         rtol=self.loss, atol=self.loss)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_tf = self.grad_tensorflow_impl()
        allclose_nparray(data_expected=input_grad_tf, data_me=input_grad_mindspore,
                         rtol=self.loss, atol=self.loss)


class SoftmaxCrossEntropyWithLogitsMock(SoftmaxCrossEntropyWithLogitsFactory):
    def __init__(self,
                 attributes={'sparse': False, 'reduction': 'none'}, inputs=None, grads=None):
        input_logits = inputs[0]
        input_labels = inputs[1]
        self.sparse = attributes.get('sparse', False)
        self.reduction = attributes.get('reduction', 'none')
        input_shape = input_logits.shape
        self.ms_type = input_logits.dtype

        super().__init__(input_shape=input_shape, reduction=self.reduction, sparse=self.sparse,
                         dtype=dtype_to_nptype(self.ms_type))
        self.logits = input_logits.asnumpy()
        self.labels = input_labels.asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()
