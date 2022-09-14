import numpy as np
import pytest
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
#from mindspore.ops import operations as P
import mindspore.common.dtype as mstype  
from mindspore.ops.operations.math_ops import Eig
class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.eig = Eig()

    def construct(self, x):
        return self.eig(x)
    
@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_fp32():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.arange(16).reshape((4,4)).astype(np.float32))
    net = Net()
    output1,output2 = net(x)
