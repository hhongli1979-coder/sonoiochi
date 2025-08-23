import mindspore
from mindspore import Tensor, nn
import numpy as np

mindspore.set_context(mode=mindspore.GRAPH_MODE)

net = nn.Conv2d(120, 240, 4, has_bias=False, weight_init='normal')
x = Tensor(np.ones([1, 120, 1024, 640]), mindspore.float32)
output = net(x).shape
print(output)


