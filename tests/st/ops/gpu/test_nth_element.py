import numpy as np
import pytest

import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_topk_small_2d():
  context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

  x_np = np.random.rand(3, 4).astype(np.float32)
  k = 4
  ms_output = P.TopK(True)(Tensor(x_np), k)
  np_output = np.sort(x_np, axis=-1)[..., ::-1][..., 0:k]
  assert np.allclose(ms_output[0].asnumpy(), np_output)

  x_np = np.random.rand(3, 4).astype(np.float32)
  k = 4
  ms_output = P.TopK(False)(Tensor(x_np), k)
  np_output = np.sort(x_np, axis=-1)[..., ::-1][..., 0:k]
  assert np.allclose(ms_output[0].asnumpy(), np_output)
    