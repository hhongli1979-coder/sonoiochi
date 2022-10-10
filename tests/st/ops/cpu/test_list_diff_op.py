import numpy as np
import mindspore as ms
from mindspore import nn, ops, Tensor
import mindspore.context as context
import pytest 


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.op = ops.ListDiff()
    def construct(self, x, y):
        return self.op(x, y)

@pytest.mark.level10
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
def test_list_diff_dynamic_shape():
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    net = Net()

    input_x_dyn = Tensor(shape=[None], dtype=ms.int32)
    input_y_dyn = Tensor(shape=[None], dtype=ms.int32)

    net.set_inputs(input_x_dyn, input_y_dyn)

    input_x = Tensor([1,2,3,4,5,6], dtype=ms.int32)
    input_y = Tensor([1,3,5], dtype=ms.int32)

    out, idx = net(input_x, input_y)
    expect_shape = (3,)

    assert out.asnumpy().shape == expect_shape
    assert idx.asnumpy().shape == expect_shape
    

    
