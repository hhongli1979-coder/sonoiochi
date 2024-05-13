import os

import mindspore as ms
# from mindspore.communication import init, scatter
from mindspore.communication import init
from mindspore.communication.comm_func import scatter_tensor, gather_into_tensor, broadcast, all_to_all_single, barrier
from mindspore.communication.management import get_rank, get_group_rank_from_world_rank, GlobalComm

import numpy as np

from mindspore import nn



class ScatterTensorNet(nn.Cell):
    def __init__(self):
        super(ScatterTensorNet, self).__init__()
    def construct(self, tensor, src):
        out = scatter_tensor(tensor, src)
        return out


def test_scatter_tensor_GRAPH_TC01():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()

    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    net = ScatterTensorNet()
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


def test_scatter_tensor_GRAPH_TC02():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()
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

def test_scatter_tensor_PYNATIVE_TC01():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    net = ScatterTensorNet()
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

def test_scatter_tensor_PYNATIVE_TC02():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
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




class CollectiveScatterNet(nn.Cell):
    def __init__(self):
        super().__init__()
    def construct(self, x, dst):
        out = gather_into_tensor(x, dst)
        return out


def test_gather_into_tensor_GRAPH_TC01():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    net = CollectiveScatterNet()
    out = net(data, 0)
    print(out)

    if rank == 0:
        d0 = np.arange(64).reshape([8, 8]).astype(np.float32)
        gt_rank0 = np.vstack([d0, d0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.array([0])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_gather_into_tensor_GRAPH_TC02():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    out = gather_into_tensor(data, 0)
    print(out)

    if rank == 0:
        d0 = np.arange(64).reshape([8, 8]).astype(np.float32)
        gt_rank0 = np.vstack([d0, d0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.array([0])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_gather_into_tensor_GRAPH_TC03():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    out = gather_into_tensor(data, 0)
    print(out)

    if rank == 0:
        d0 = np.arange(64).reshape([8, 8]).astype(np.float32)
        gt_rank0 = np.vstack([d0, d0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.array([0])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_gather_into_tensor_PYNATIVE_TC01():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    net = CollectiveScatterNet()
    out = net(data, 0)
    print(out)

    if rank == 0:
        d0 = np.arange(64).reshape([8, 8]).astype(np.float32)
        gt_rank0 = np.vstack([d0, d0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.array([0])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_gather_into_tensor_PYNATIVE_TC02():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    out = gather_into_tensor(data, 0)
    print(out)

    if rank == 0:
        d0 = np.arange(64).reshape([8, 8]).astype(np.float32)
        gt_rank0 = np.vstack([d0, d0])
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.array([0])
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst



class BoardcastNet(nn.Cell):
    def __init__(self):
        super().__init__()
    def construct(self, x, dst):
        out = broadcast(x, dst)
        return out


def test_broadcast_GRAPH_TC01():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    net = BoardcastNet()
    out = net(data, 0)
    print(out)

    if rank == 0:
        gt_rank0 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_broadcast_GRAPH_TC02():
    ms.set_context(mode=ms.GRAPH_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    out = broadcast(data, 0)
    print(out)

    if rank == 0:
        gt_rank0 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_broadcast_PYNATIVE_TC01():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    net = BoardcastNet()
    out = net(data, 0)
    print(out)

    if rank == 0:
        gt_rank0 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst


def test_broadcast_PYNATIVE_TC02():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    out = broadcast(data, 0)
    print(out)

    if rank == 0:
        gt_rank0 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank0, out.asnumpy())
        assert rst
    else:
        gt_rank1 = np.arange(8).reshape([2, 4]).astype(np.float32)
        rst = np.allclose(gt_rank1, out.asnumpy())
        assert rst

if __name__ == "__main__":
    test_scatter_tensor_GRAPH_TC01()
    # test_scatter_tensor_GRAPH_TC02()
    # test_scatter_tensor_PYNATIVE_TC01()
    # test_scatter_tensor_PYNATIVE_TC02()


    # test_gather_into_tensor_GRAPH_TC01()
    # test_gather_into_tensor_GRAPH_TC02()
    # test_gather_into_tensor_PYNATIVE_TC01()
    # test_gather_into_tensor_PYNATIVE_TC02()


    # test_broadcast_GRAPH_TC01()
    # test_broadcast_GRAPH_TC02()
    # test_broadcast_PYNATIVE_TC01()
    # test_broadcast_PYNATIVE_TC02()