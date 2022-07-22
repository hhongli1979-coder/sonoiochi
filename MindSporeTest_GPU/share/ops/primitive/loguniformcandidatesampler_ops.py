import tensorflow as tf
from mindspore.nn import Cell
from mindspore import Tensor
from ...utils import allclose_nparray
import mindspore.ops.operations as P
from ...meta import OpsFactory
import numpy as np


class LogUniformCandidateSampler(Cell):
    def __init__(self, num_true=1, num_sampled=5, unique=True, range_max=5, seed=0):
        super().__init__()
        self.op = P.LogUniformCandidateSampler(num_true, num_sampled, unique, range_max, seed)

    def construct(self, true_classes):
        return self.op(true_classes)


class LogUniformCandidateSamplerFactory(OpsFactory):
    def __init__(self, batch_size, dtype, num_true=1, num_sampled=5, unique=True,
                 range_max=5, seed=0):
        super().__init__()
        self.true_classes_np = np.random.rand(batch_size, num_true).astype(dtype)
        self.num_true = num_true
        self.num_sampled = num_sampled
        self.unique = unique
        self.range_max = range_max
        self.seed = seed
        self.dtype = dtype

    def forward_mindspore_impl(self):
        true_classes = Tensor(self.true_classes_np)
        net = LogUniformCandidateSampler(self.num_true, self.num_sampled, self.unique,
                                         self.range_max, self.seed)
        out = net(true_classes)
        return out[0].asnumpy(), out[1].asnumpy(), out[2].asnumpy()

    def forward_tensorflow_impl(self):
        true_classes = tf.constant(self.true_classes_np.astype(np.int64))
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            out = sess.run(
                tf.random.log_uniform_candidate_sampler(
                    true_classes,
                    num_true=self.num_true,
                    num_sampled=self.num_sampled,
                    unique=self.unique,
                    range_max=self.range_max,
                    seed=self.seed,
                    name=None,
                )
            )
        return out[0], out[1], out[2]

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_tf = self.forward_tensorflow_impl()
        allclose_nparray(out_tf[0].shape, out_me[0].shape, self.loss, self.loss)
        allclose_nparray(out_tf[1].shape, out_me[1].shape, self.loss, self.loss)
        allclose_nparray(out_tf[2].shape, out_me[2].shape, self.loss, self.loss)
