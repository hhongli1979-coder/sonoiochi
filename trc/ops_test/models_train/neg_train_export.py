import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleFlatLayer
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

BATCH, CHANNELS = 2, 32

class NegLayer(nn.Cell):
    def __init__(self, channels):
        super().__init__()
        self.drop = nn.Dropout(keep_prob=1.0) 
        self.neg = P.Neg()

    def construct(self, x):
        x = self.neg(x)
        x = self.drop(x)
        return x

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = SingleFlatLayer(NegLayer(CHANNELS), CHANNELS)
  n.to_float(mstype.float16)
  n.layer.drop.to_float(mstype.float32)


  x = Tensor(np.random.randn(BATCH, CHANNELS), mstype.float32)
  optimizer = nn.Momentum(n.trainable_params(), learning_rate=1e-2, momentum=0.9)
  WrapAndExport(n, None, optimizer, x, "neg", epoch_num)

if __name__ == "__main__":
  export()
