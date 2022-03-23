import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from ops_utils import WrapAndExport, SingleLayer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

def export(epoch_num=1):
    context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
    n = SingleLayer(P.LogSoftmax(), CHANNELS)

    x = Tensor(np.random.normal(10., 1., (BATCH,CHANNELS,HEIGHT,WIDTH)), mstype.float32)
    WrapAndExport(n, None, None, x, "log_softmax", epoch_num)

if __name__ == "__main__":
    export()

