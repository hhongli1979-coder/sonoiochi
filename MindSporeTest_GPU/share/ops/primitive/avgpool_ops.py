import tensorflow as tf
import numpy as np
from mindspore import Tensor
from mindspore.common import dtype_to_nptype
import mindspore.nn as nn
import mindspore.ops.operations as op
from ...utils import allclose_nparray
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


class AvgPool(nn.Cell):
    def __init__(self, ksize=1, stride=1, padmode="VALID", data_format='NCHW'):
        super().__init__()
        self.avgpool = op.AvgPool(kernel_size=ksize, strides=stride, pad_mode=padmode,
                                  data_format=data_format)

    def construct(self, input_x):
        return self.avgpool(input_x)


class AvgPoolMock(OpsFactory):
    def __init__(self, attributes={'kernel_size': 1, 'stride': 1, 'pad_mode': 'valid',
                                   'data_format': 'NCHW'}, inputs=None, grads=None):
        self.input_x = inputs[0]
        self.ms_type = self.input_x.dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))
        self.input_shape = self.input_x.shape
        self.ksize = attributes.get('kernel_size', 1)
        self.stride = attributes.get('stride', 1)
        self.pad_mode = attributes.get('pad_mode', 'valid')
        self.data_format = attributes.get('data_format', 'NCHW')
        self.input_np = self.input_x.asnumpy()
        self.ks_tf = [self.ksize, self.ksize]
        self.sd_tf = [self.stride, self.stride]
        if isinstance(self.ksize, tuple):
            self.ks_tf = self.ksize
        if isinstance(self.stride, tuple):
            self.sd_tf = self.stride
        self.pad_tf = self.pad_mode.upper()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = AvgPool(ksize=self.ksize, stride=self.stride, padmode=self.pad_mode,
                      data_format=self.data_format)
        out = net(self.input_x)
        if  self.output_grad_np is None:
            self.output_grad_np = out.asnumpy()
        return out.asnumpy()

    def grad_mindspore_impl(self):
        if self.output_grad_np is None:
            self.output_grad_np = self.forward_mindspore_impl()
        output_grad = Tensor(self.output_grad_np)
        net = AvgPool(ksize=self.ksize, stride=self.stride, padmode=self.pad_mode,
                      data_format=self.data_format)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        input_grad = grad_net(self.input_x, output_grad)
        return input_grad.asnumpy()

    def forward_tensorflow_impl(self):
        if self.data_format == 'NCHW':
            x = tf.Variable(self.input_np.transpose(0, 2, 3, 1).astype(np.float32), trainable=True)
        if self.data_format == 'NHWC':
            x = tf.Variable(self.input_np.astype(np.float32), trainable=True)
        out = tf.nn.avg_pool2d(x,
                             ksize=(1, self.ks_tf[0], self.ks_tf[1], 1),
                             strides=(1, self.sd_tf[0], self.sd_tf[1], 1),
                             padding=self.pad_tf,
                             data_format='NHWC')
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(out)

        out = out_tf.transpose(0, 3, 1, 2)
        return out.astype(self.dtype)

    def grad_tensorflow_impl(self):
        if self.data_format == 'NCHW':
            x = tf.Variable(self.input_np.transpose(0, 2, 3, 1).astype(np.float32), trainable=True)
            out_grad = self.output_grad_np.transpose(0, 2, 3, 1).astype(np.float32)
        if self.data_format == 'NHWC':
            x = tf.Variable(self.input_np.astype(np.float32), trainable=True)
            out_grad = self.output_grad_np.astype(np.float32)
        out = tf.nn.avg_pool2d(x,
                             ksize=(1, self.ks_tf[0], self.ks_tf[1], 1),
                             strides=(1, self.sd_tf[0], self.sd_tf[1], 1),
                             padding=self.pad_tf,
                             data_format='NHWC')
        dx = tf.gradients(ys=out, xs=[x], grad_ys=out_grad)
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out_tf = sess.run(dx)
        return out_tf[0].transpose(0, 3, 1, 2).astype(self.dtype)

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        if self.data_format == 'NHWC':
            try:
                allclose_nparray(out_tf.transpose(0, 2, 3, 1), out_mindspore, self.loss, self.loss)
            except AssertionError:
                allclose_nparray(out_tf.transpose(0, 2, 3, 1), out_mindspore, self.loss * 10,
                                 self.loss * 10)
        if self.data_format == 'NCHW':
            try:
                allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)
            except AssertionError:
                allclose_nparray(out_tf, out_mindspore, self.loss * 10, self.loss * 10)

    def grad_cmp(self):
        input_grad_mindspore = self.grad_mindspore_impl()
        input_grad_tf = self.grad_tensorflow_impl()
        if self.data_format == 'NHWC':
            allclose_nparray(input_grad_tf.transpose(0, 2, 3, 1), input_grad_mindspore, self.loss,
                             self.loss)
        if self.data_format == 'NCHW':
            allclose_nparray(input_grad_tf, input_grad_mindspore, self.loss, self.loss)
