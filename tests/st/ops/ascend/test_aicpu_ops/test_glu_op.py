import numpy as np
import torch
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation

class GLU(nn.Cell):
    def __init__(self):
        super(GLU, self).__init__()
        axis = 1
        self.glu = P.GLU(axis)
    def construct(self, x):
    	return self.glu(x)

    def test_glu():
    	x = Tensor(np.arange(2 * 2 * 2).reshape(2, 2, 2).astype(np.float32))
    	y = torch.nn.functional.glu(x, 1)
    	expect = y.numpy()
   	context.set_context(mode=context.GRAPH_MODE, device_target= "Ascend")
    	glu = GLU()
    	output = glu(x)
    	assert (output.asnumpy() == expect).all()  

    def test_glu2():
    	x = Tensor(np.arange(3 * 4 * 1).reshape(3, 4, 1).astype(np.float32))
    	y = torch.nn.functional.glu(x, 1)
    	expect = y.numpy()
    	context.set_context(mode=context.PYNATIVE_MODE, device_target= "Ascend")
    	glu = GLU()
    	output = glu(x)
    	assert (output.asnumpy() == expect).all()  
