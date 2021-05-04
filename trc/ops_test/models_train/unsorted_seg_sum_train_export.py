import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleFlatLayer
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH, CHANNELS = 2, 32


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.unsorted_segment_sum = P.UnsortedSegmentSum()
        self.num_segments = 3
        self.segment_ids = Tensor([0, 1], mstype.int32)

    def construct(self, x):
        x = self.unsorted_segment_sum(x, self.segment_ids, self.num_segments)
        return x


def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  x = Tensor(np.random.randn(BATCH, CHANNELS), mstype.float32)
  
  net = Net()
  n = SingleFlatLayer(net, CHANNELS)

  optimizer = nn.SGD(n.trainable_params(), learning_rate=1e-2, momentum=0.9)
  WrapAndExport(n, None, optimizer, x, "unsorted_seg_sum", epoch_num)

if __name__ == "__main__":
  export()
