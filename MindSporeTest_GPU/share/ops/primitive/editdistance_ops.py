import tensorflow as tf
from mindspore.ops import operations as op
from mindspore.nn import Cell
from mindspore.common import dtype_to_nptype
from ...meta import OpsFactory
from ...utils import allclose_nparray


class EditDistance(Cell):
    def __init__(self, h_shape, t_shape, normalize=True):
        super().__init__()
        self.editdistance = op.EditDistance(normalize=normalize)
        self.h_shape = h_shape
        self.t_shape = t_shape

    def construct(self, h_indices, h_values, t_indices, t_values):
        return self.editdistance(h_indices, h_values, self.h_shape, t_indices, t_values,
                                 self.t_shape)


class EditDistanceMock(OpsFactory):
    def __init__(self, attributes={}, inputs=None, grads=None):
        self.ms_type = inputs[0].dtype
        super().__init__(dtype=dtype_to_nptype(self.ms_type))
        self.normalize = attributes.get('normalize', True)
        self.h_indices = inputs[0]
        self.h_indices_np = inputs[0].asnumpy()
        self.h_values = inputs[1]
        self.h_values_np = inputs[1].asnumpy()
        self.h_shape = inputs[2]
        self.h_shape_np = inputs[2].asnumpy()
        self.t_indices = inputs[3]
        self.t_indices_np = inputs[3].asnumpy()
        self.t_values = inputs[4]
        self.t_values_np = inputs[4].asnumpy()
        self.t_shape = inputs[5]
        self.t_shape_np = inputs[5].asnumpy()

        if grads is None or len(grads) == 0:
            self.output_grad_np = None
        else:
            self.output_grad_np = grads[0].asnumpy()

    def forward_mindspore_impl(self):
        net = EditDistance(self.h_shape, self.t_shape, normalize=self.normalize)
        out = net(self.h_indices, self.h_values, self.t_indices, self.t_values)
        return out.asnumpy()

    def forward_tensorflow_impl(self):
        hypothesis = tf.sparse.SparseTensor(self.h_indices_np, self.h_values_np, self.h_shape_np)
        truth = tf.sparse.SparseTensor(self.t_indices_np, self.t_values_np, self.t_shape_np)
        out = tf.edit_distance(hypothesis, truth, normalize=self.normalize)
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out)
        return out_tf

    def forward_cmp(self):
        out_mindspore = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf, out_mindspore, self.loss, self.loss)
