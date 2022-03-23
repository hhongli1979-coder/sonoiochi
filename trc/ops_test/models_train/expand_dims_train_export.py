import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from ops_utils import WrapAndExport, SingleLayer
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

class ExpandDimsLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.ones = P.Ones()
        self.layer = P.AddN()
        self.expand = P.ExpandDims()
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        x = self.expand(x, 4)
        ones = self.ones(x.shape, mstype.float32)
        x = self.layer((x, ones))
        x = self.mean(x, (2, 3, 4))
        return x

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = ExpandDimsLayer()
  x = Tensor(np.random.normal(0., 5., (BATCH, CHANNELS, HEIGHT, WIDTH)), mstype.float32)
  WrapAndExport(n, None, None, x, "expand_dims", epoch_num)

if __name__ == "__main__":
  export()
