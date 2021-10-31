
import numpy as np

import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.neg = P.Neg()

    def construct(self, x):
        return self.neg(x)


x = np.ones([1, 3, 3, 4]).astype(np.float32)



def test_net():
    neg = Net()
    output = neg(Tensor(x))
    print(x)
    print(output.asnumpy())
