import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import composite as C
import mindspore.common.dtype as mstype  
import pytest

import time

context.set_context(mode=context.GRAPH_MODE, device_target='GPU')

class Net(nn.Cell):
    def __init__(self, sample, replacement, seed=0):
        super(Net, self).__init__()
        self.sample = sample
        self.replacement =replacement
        self.seed = seed
        
    def construct(self, x):
        return C.multinomialwithreplacement(x, self.sample, self.replacement, self.seed)

@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multinomial_with_replacement():
    x0 = Tensor(np.array([0.9, 0.0, 0.3, 0.5]).astype(np.float32))
    x1 = Tensor(np.array([[0.9, 0.2], [0.9, 0.2]]).astype(np.float16))
    x2 = Tensor(np.array([0, 10, 3, 0]).astype(np.float64))
    net0 = Net(3, True, 20)
    net1 = Net(6, True, 20)
    net2 = Net(4, True, 20)
    net3 = Net(4, False, 20)
    out0 = net0(x0)
    out1 = net1(x0)
    out2 = net2(x1)
    x3 = Tensor(np.array([0, 9, 0, 3]).astype(np.float32))
    net3 = Net(2, True, 20)
    net4 = Net(2, False, 20)
    net5 = Net(4, True, 20)
    net6 = Net(4, False, 20)
    net7 = Net(6, True, 20)
    out3 = net3(x3)
    out4 = net4(x3)
    out5 = net5(x3)
    out6 = net6(x3)
    out7 = net7(x3)

    assert out0.asnumpy().shape == (3,)
    assert out1.asnumpy().shape == (6,)
    assert out2.asnumpy().shape == (2, 4)
    assert out3.asnumpy().shape == (2,)
    assert out4.asnumpy().shape == (2,)
    assert out5.asnumpy().shape == (4,)
    assert out6.asnumpy().shape == (4,)
    assert out7.asnumpy().shape == (6,)