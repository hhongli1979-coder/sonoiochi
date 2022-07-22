from mindspore import Tensor
from mindspore.nn import Cell
import mindspore.ops.operations as op
from ...meta import OpsFactory
import numpy as np
from mindspore.common.dtype import pytype_to_dtype


class TruncatedNormal(Cell):
    def __init__(self, shape, seed, dtype):
        super().__init__()
        self.op = op.TruncatedNormal(seed, dtype)
        self.add = op.TensorAdd()
        self.shape = tuple(shape)

    def construct(self, input):
        x = self.op(self.shape)
        x = self.add(x, input)
        return x


class TruncatedNormalFactory(OpsFactory):
    def __init__(self, input_shape, seed=0, dtype=np.float32):
        super().__init__(dtype=dtype)
        self.shape = input_shape
        self.seed = seed
        self.dtype_me = pytype_to_dtype(dtype)
        self.input_np = np.random.randn(*input_shape).astype(dtype=dtype)

    def forward_mindspore_impl(self):
        net = TruncatedNormal(self.shape, self.seed, self.dtype_me)
        input = Tensor(self.input_np)
        out = net(input)
        return out.asnumpy()
