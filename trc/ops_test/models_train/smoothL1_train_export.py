import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleFlatLayer

BATCH, CHANNELS = 2, 32

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU", save_graphs=False)
  n = SingleFlatLayer(P.Neg(), CHANNELS)

  logits = Tensor(np.random.randn(BATCH, CHANNELS), mstype.float32)
  optimizer = nn.Momentum(n.trainable_params(), learning_rate=1e-2, momentum=0.9)
  loss = P.SmoothL1Loss()
  WrapAndExport(n, loss, optimizer, logits, "smoothL1", epoch_num)

if __name__ == "__main__":
  export()
