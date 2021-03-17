import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleLayer

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 32, 32

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  n = SingleLayer(nn.LayerNorm((CHANNELS, HEIGHT, WIDTH), begin_norm_axis=1, begin_params_axis=1), CHANNELS)

  x = Tensor(np.random.randn(BATCH, CHANNELS, HEIGHT, WIDTH), mstype.float32)
  WrapAndExport(n, None, None, x, "layer_norm", epoch_num)

if __name__ == "__main__":
  export()

