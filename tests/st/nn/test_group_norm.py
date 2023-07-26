import numpy as np
import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
import torch

@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_group_norm_3d(mode):
    ms.set_context(mode=mode)
    a = np.random.random((2, 6, 4)).astype(np.float32)
    group_norm_op = nn.GroupNorm(2, 6)
    x = Tensor(a)
    output = group_norm_op(x)
    torch_out = torch.group_norm(torch.tensor(a), 2)
    assert np.allclose(output.asnumpy(), torch_out.numpy(), atol=1e-5, rtol=1e-5)
