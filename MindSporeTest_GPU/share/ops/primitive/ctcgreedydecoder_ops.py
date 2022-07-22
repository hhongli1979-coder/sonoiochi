import tensorflow as tf
import numpy as np
import mindspore.ops.operations as op
from mindspore import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...meta import OpsFactory
import re
import json


class CTCGreedyDecoder(Cell):
    def __init__(self, merge_repeated=True):
        super().__init__()
        self.ctcgreedydecoder = op.CTCGreedyDecoder(merge_repeated)

    def construct(self, inputs, sequence_length):
        out = self.ctcgreedydecoder(inputs, sequence_length)
        return out[2], out[3]


class CTCGreedyDecoderFactory(OpsFactory):
    def __init__(self, input_shape, sequence_shape, merge_repeated=True, dtype1=np.float32,
                 dtype2=np.int32):
        super().__init__(dtype=dtype1)
        self.input_np = np.random.randn(*input_shape).astype(dtype1)
        self.sequence_length = np.random.randn(*sequence_shape).astype(dtype2)
        self.merge_repeated = merge_repeated

    def forward_mindspore_impl(self):
        inputa = Tensor(self.input_np)
        sequence_length = Tensor(self.sequence_length)
        net = CTCGreedyDecoder(self.merge_repeated)
        output = net(inputa, sequence_length)
        return output[0].asnumpy(), output[1].asnumpy()

    def forward_tensorflow_impl(self):
        graph = tf.Graph()
        with graph.as_default():
            x = tf.Variable(self.input_np)
            sequence_length = tf.Variable(self.sequence_length)
            op_tf = tf.nn.ctc_greedy_decoder(
                inputs=x, sequence_length=sequence_length, merge_repeated=self.merge_repeated)
            with tf.compat.v1.Session() as sess:
                sess.run(tf.compat.v1.global_variables_initializer())
                output = sess.run(op_tf)
        # output[0]的值类型为[SparseTensorValue(indices=array(...), values=array(...), dense_shape=array(...))]
        decoded_shape = json.loads(re.findall(r'[(](.*?)[)]', str(output[0]).split('=')[-1])[0])
        return decoded_shape, output[1]

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_me = self.forward_mindspore_impl()
        allclose_nparray(out_tf[0], out_me[0], self.loss, self.loss)
        allclose_nparray(out_tf[1], out_me[1], self.loss, self.loss)
