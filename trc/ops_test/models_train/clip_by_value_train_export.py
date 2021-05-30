import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from ops_utils import WrapAndExport, SingleLayer
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

class ClipByValueLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.min_value = Tensor(1., mstype.float32)
        self.max_value = Tensor(2., mstype.float32)
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        x = C.clip_by_value(x, self.min_value, self.max_value)
        x = self.mean(x, (2, 3))
        return x

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = ClipByValueLayer()
  x = Tensor(np.random.normal(0., 5., (BATCH,CHANNELS,HEIGHT,WIDTH)), mstype.float32)
  WrapAndExport(n, None, None, x, "clip_by_value", epoch_num)

if __name__ == "__main__":
  export()
