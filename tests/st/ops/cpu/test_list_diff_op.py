import numpy as np
import mindspore as ms
from mindspore import nn, ops, Tensor
import mindspore.context as context
import pytest 

context.set_context(device_target="CPU")


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.op = ops.ListDiff()
    def construct(self, x, y):
        return self.op(x, y)


def test_list_diff_dynamic_shape():
    net = Net()

    input_x_dyn = Tensor(shape=[None], dtype=ms.int32)
    input_y_dyn = Tensor(shape=[None], dtype=ms.int32)

    net.set_inputs(input_x_dyn, input_y_dyn)

    input_x = Tensor([1,2,3,4,5,6], dtype=ms.int32)
    input_y = Tensor([1,3,5], dtype=ms.int32)

    out, idx = net(input_x, input_y)

    print('out:\n', out)

    print('idx:\n', idx)
