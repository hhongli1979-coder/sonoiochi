import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from ops_utils import WrapAndExport, SingleLayer
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH = 2
CHANNELS = 3
HEIGHT = 32
WIDTH = 32

class FillLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.fill = P.Fill()
        self.layer = P.AddN()
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        fill = self.fill(mstype.float32, x.shape, 2.0)
        x = self.layer((x, fill))
        x = self.mean(x, (2, 3))
        return x

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = FillLayer()
  x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
  WrapAndExport(n, None, None, x, "fill", epoch_num)

