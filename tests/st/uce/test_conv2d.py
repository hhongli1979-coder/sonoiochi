import mindspore as ms
from mindspore import Tensor, nn
from mindspore.utils import send_recv
import numpy as np

net = nn.Conv2d(120, 240, 4, has_bias=False, weight_init='normal')
x = Tensor(np.ones([1, 120, 1024, 640]), ms.float32)
output = net(x)
print(output.asnumpy().shape)

send_recv([x, net.weight], src_rank=0, dst_rank=1)
