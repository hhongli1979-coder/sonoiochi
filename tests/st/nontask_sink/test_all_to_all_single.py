import os
import numpy as np

import mindspore as ms
from mindspore import nn
from mindspore.communication import init
from mindspore.communication.comm_func import all_to_all_single
from mindspore.communication.management import get_rank

np.random.seed(1)
os.environ['GRAPH_OP_RUN'] = str(1)
os.environ['HCCL_WHITELIST_DISABLE'] = str(1)
ms.context.set_context(mode=ms.context.PYNATIVE_MODE, device_target="Ascend")
init()


class AllToAllSingleNet(nn.Cell):
    def __init__(self):
        super(AllToAllSingleNet, self).__init__()

    def construct(self, tensor):
        out = all_to_all_single(tensor)
        return out


def test_hccl_all_to_all_single_func_in_cell_2p():
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    net = AllToAllSingleNet()
    out = net(data)

    if rank == 0:
        gt_rank0 = np.arange(0, 4).reshape([1, 4]).astype(np.float32)
        gt_rank0 = np.vstack([gt_rank0, gt_rank0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(4, 8).reshape([1, 4]).astype(np.float32)
        gt_rank1 = np.vstack([gt_rank1, gt_rank1])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_hccl_all_to_all_single_func_2p():
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    out = all_to_all_single(data, 0)

    if rank == 0:
        gt_rank0 = np.arange(0, 4).reshape([1, 4]).astype(np.float32)
        gt_rank0 = np.vstack([gt_rank0, gt_rank0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(4, 8).reshape([1, 4]).astype(np.float32)
        gt_rank1 = np.vstack([gt_rank1, gt_rank1])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


test_hccl_all_to_all_single_func_2p()