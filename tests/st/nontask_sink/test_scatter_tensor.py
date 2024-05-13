import os
import numpy as np

import mindspore as ms
from mindspore import nn
from mindspore.communication import init
from mindspore.communication.comm_func import scatter_tensor
from mindspore.communication.management import get_rank

np.random.seed(1)
os.environ['GRAPH_OP_RUN'] = str(1)
os.environ['HCCL_WHITELIST_DISABLE'] = str(1)
ms.context.set_context(mode=ms.context.PYNATIVE_MODE, device_target="Ascend")
init()


class ScatterTensorFuncNet(nn.Cell):
    def __init__(self):
        super(ScatterTensorFuncNet, self).__init__()

    def construct(self, tensor, src):
        out = scatter_tensor(tensor, src)
        return out


def test_hccl_scatter_tensor_func_in_cell_2p():
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    net = ScatterTensorFuncNet()
    out = net(data, 0)
    print(out)
    if rank == 0:
        gt_rank0 = np.arange(0, 32).reshape([4, 8]).astype(np.float32)
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(32, 64).reshape([4, 8]).astype(np.float32)
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_hccl_scatter_tensor_func_2p():
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    out = scatter_tensor(data, 0)
    print(out)
    if rank == 0:
        gt_rank0 = np.arange(0, 32).reshape([4, 8]).astype(np.float32)
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(32, 64).reshape([4, 8]).astype(np.float32)
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


test_hccl_scatter_tensor_func_2p()