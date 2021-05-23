import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleFlatLayer

BATCH, CHANNELS = 2, 32

class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.strided_slice = P.StridedSlice()
        self.begin = (0, 0)
        self.end = (1, 1)
        self.strides = (1, 1)

    def construct(self, x):
        x = self.strided_slice(x, self.begin, self.end, self.strides)
        return x

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  x = Tensor(np.random.randn(BATCH, CHANNELS), mstype.float32)
  net = Net()
  n = SingleFlatLayer(net, CHANNELS)
  # n = SingleFlatLayer(P.StridedSlice()(x, (0, 0), (1, 1), (1, 1)), CHANNELS)


  optimizer = nn.Momentum(n.trainable_params(), learning_rate=1e-2, momentum=0.9)
  WrapAndExport(n, None, optimizer, x, "strided_slice", epoch_num)

if __name__ == "__main__":
  export()
