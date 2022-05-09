import numpy as np
import pytest
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype 
from mindspore.common.api import ms_function
import mindspore.ops.operations as op
import mindspore.nn as nn

class NextAfterNet(nn.Cell):
    def __init__(self):
        super(NextAfterNet, self).__init__()
        self.nextafter = op.NextAfter()


    def construct(self, x, y):
        return self.nextafter(x, y) 


# context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
# nextafter = NextAfterNet()
# out = nextafter([1,2], [2,1])
# print(out)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter__graph():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.array([2, 1]).astype(np.float32))
    y = Tensor(np.array([1, 2]).astype(np.float32))
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float32'

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter__graph():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.array([2, 1]).astype(np.float64))
    y = Tensor(np.array([1, 2]).astype(np.float64))
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float64'