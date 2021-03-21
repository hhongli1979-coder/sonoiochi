import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from ops_utils import WrapAndExport, SingleLayer
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

class GatherLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.gather = P.Gather()
        self.indices = Tensor(np.array([1, 2]), mstype.int32)
        self.flatten = P.Flatten()

    def construct(self, x):
        y = self.bias_add(x, self.bias)
        x = self.gather(x, self.indices, 1)
        x = self.flatten(x)
        return x

def export(epoch_num=1):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
    x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
    WrapAndExport(GatherLayer(), None, None, x, "gather", epoch_num)

if __name__ == "__main__":
    export()

