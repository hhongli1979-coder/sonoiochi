import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from ops_utils import WrapAndExport, SingleLayer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

class OnesLayer(nn.Cell):
    def __init__(self):
        super().__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.ones = P.Ones()
        self.layer = P.AddN()
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        ones = self.ones(x.shape, mstype.float32)
        x = self.layer((x, ones))
        x = self.mean(x, (2, 3))
        return x

def export(epoch_num=1):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
    n = OnesLayer()

    x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
    optimizer = nn.SGD(n.trainable_params(), learning_rate=1e-2, momentum=0.9, dampening=0.1, weight_decay=0.0,
                       nesterov=False, loss_scale=1.0)
    WrapAndExport(n, None, optimizer, x, "ones", epoch_num)

if __name__ == "__main__":
    export()

