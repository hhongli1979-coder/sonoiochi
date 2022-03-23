import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from ops_utils import WrapAndExport, SingleLayer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

class ClipByGlobalNormLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.flatten = P.Flatten()

    def construct(self, x):
        y = self.bias_add(x, self.bias)
        (x,y) = C.clip_by_global_norm((x,y), 1.0)
        x = self.flatten(x)
        return x

def export(epoch_num=1):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
    n = ClipByGlobalNormLayer()

    x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
    WrapAndExport(n, None, None, x, "clip_by_global_norm", epoch_num)

if __name__ == "__main__":
    export()

