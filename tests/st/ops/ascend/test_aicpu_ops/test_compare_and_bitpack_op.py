import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation


class CompareAndBitpackNet(nn.Cell):
    def __init__(self):
        super(CompareAndBitpackNet, self).__init__()
        self.compareAndBitPack = P.CompareAndBitpack()
        return

    def construct(self, x, threshold):
        return self.compareAndBitPack(x, threshold)


def test_conv2d():
    x = Tensor(np.array([1, 2, 1, 4, 1, 6, 1, 8]).astype(np.float32))
    threshold = Tensor(np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]).astype(np.float32))
    expect = Tensor(np.array([85]).astype(np.float32))
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=4)
    compareABpack = CompareAndBitpackNet()
    output = compareABpack(x, threshold)
    assert (output.asnumpy() == expect).all()  # 判断算子结果是否符合预期
