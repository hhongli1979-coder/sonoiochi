import mindspore as ms
from mindspore import Tensor, nn
from mindspore._c_expression import clean_tdt_channel
import numpy as np

def test_clean_tdt_channel():
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend')

    net = nn.Conv2d(120, 240, 4, has_bias=False, weight_init='normal')
    x = Tensor(np.ones([1, 120, 1024, 640]), ms.float32)
    output = net(x)
    print(output.asnumpy().shape)

    clean_tdt_channel()
