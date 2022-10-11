import numpy as np
import pytest
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
#from mindspore.ops import operations as P
import mindspore.common.dtype as mstype  
from mindspore.ops.operations.math_ops import Eig
class Net(nn.Cell):
    def __init__(self,compute_v):
        super(Net, self).__init__()
        self.eig = Eig(compute_v)
        # self.compute_v=compute_v
    def construct(self, x):
        return self.eig(x)
    
# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_eig_fp32():
#     context.set_context(mode=context.GRAPH_MODE, device_target='GPU',device_id=2)
#     x = Tensor(np.arange(9).reshape((3,3)).astype(np.float64))
#     net = Net(False)
#     net(x)
    # print(output1,output2)
    # type = output1.asnumpy().dtype
# assert type == 'float32' 

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_eig_pynative():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU',device_id=3)
    input_x = Tensor(np.array([[1.0, 0.0], [0.0, 2.0]]).astype(np.float32))
    compute_v=False
    eig = Eig(compute_v)
    u,v=eig(input_x)
    print(u,v)
    type = u.asnumpy().dtype
# assert type == 'float32'
