import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleFlatLayer, wrapFp16Layer

BATCH, CHANNELS = 2, 32

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = SingleFlatLayer(wrapFp16Layer(P.Tanh()), CHANNELS)
  n.to_float(mstype.float16)


  x = Tensor(np.random.randn(BATCH,CHANNELS), mstype.float32)
  optimizer = nn.Momentum(n.trainable_params(), learning_rate=1e-2, momentum=0.9)
  WrapAndExport(n, None, optimizer, x, "tanh", epoch_num)

if __name__ == "__main__":
  export()
