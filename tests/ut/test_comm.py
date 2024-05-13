import os

import mindspore as ms
# from mindspore.communication import init, scatter
from mindspore.communication import init
from mindspore.communication import comm
from mindspore.communication.management import get_rank, get_group_rank_from_world_rank

import numpy as np

from mindspore import nn




############################# scatter_tensor ##################################
def test_scatter_tensor():
    ms.set_context(mode=ms.GRAPH_MODE)
    # ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    data = ms.Tensor(np.arange(64).reshape([8, 8]).astype(np.float32))
    out = comm.scatter_tensor(tensor=data, src=0)
    # out = ms.communication.scatter_tensor(tensor=data, src=0)
    print("output:")
    print(out)

# if __name__ == "__main__":
#     ms.set_context(mode=ms.GRAPH_MODE)
#     # ms.set_context(mode=ms.PYNATIVE_MODE)
#     net = ScatterTensorNetwork()
#     data = ms.Tensor(np.ones([8, 8]).astype(np.float32))
#     out = net(tensor=data, src=0)
#     # output = net(input)
#     print("output:")
#     print(out)

# from mindspore.ops.operations.comm_ops import CollectiveScatter
# class CollectiveScatterNet(nn.Cell):
#     def __init__(self):
#         super().__init__()
#         self.collective_scatter = CollectiveScatter(src_rank=0)
#     def construct(self, x):
#         out = self.collective_scatter(x)
#         return out

# if __name__ == "__main__":
#     import mindspore.nn as nn
#     import numpy as np
#     from mindspore import Tensor
#     from mindspore.communication.management import init, get_rank
    
#     # Launch 4 processes.
#     init()
#     input = Tensor(np.ones([8, 8]).astype(np.float32))
#     net = CollectiveScatterNet()
#     output = net(input)
#     print(output)



############################# all_to_all_single ##################################
def test_all_to_all_single():
    ms.set_context(mode=ms.GRAPH_MODE)
    # ms.set_context(mode=ms.PYNATIVE_MODE)   
    init()
    rank_id = int(os.getenv("RANK_ID"))
    data = ms.Tensor(np.arange(64).reshape([2, 4, 8]).astype(np.float32))
    print("data:")
    print(data)
    out = comm.all_to_all_single(tensor=data)
    print("output:")
    print(out)


############################# broadcast ##################################
def test_broadcast():
    # ms.set_context(mode=ms.GRAPH_MODE)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    out = comm.broadcast(tensor=data, src=0)
    # out = ms.communication.scatter_tensor(tensor=data, src=0)
    print("output:")
    print(out)


############################# gather_into_tensor ##################################
def test_gather_into_tensor():
    ms.set_context(mode=ms.GRAPH_MODE)
    # ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    out = comm.gather_into_tensor(tensor=data, dst=0)
    # out = ms.communication.scatter_tensor(tensor=data, src=0)
    print("output:")
    print(out)


############################# send ##################################

def test_send_receive():
    # ms.set_context(mode=ms.GRAPH_MODE)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    if rank == 0:
        comm.send(tensor=data, dst=1)
        print(f"Rank: {rank}, Send.")
    else:
        out = comm.receive([2, 4], np.float32, src=0)
        print(f"Rank: {rank}, Receive:")
        print(out)
    # out = ms.communication.scatter_tensor(tensor=data, src=0)
    # print("output:")
    # print(out) 

import mindspore.ops as ops
import mindspore.nn as nn
from mindspore.communication import init
from mindspore import Tensor
import numpy as np


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.recv = ops.Receive(sr_tag=0, src_rank=0, shape=[2, 4], dtype=ms.float32,
                                group="hccl_world_group")
    def construct(self):
        out = self.recv()
        return out


def test_send_receive_2():
    ms.set_context(mode=ms.PYNATIVE_MODE)
    init()
    rank = get_rank()
    data = ms.Tensor(np.arange(8).reshape([2, 4]).astype(np.float32))
    if rank == 0:
        comm.send(tensor=data, dst=1)
        print(f"Rank: {rank}, Send.")
    else:
        net = Net()
        out = net()
        print(f"Rank: {rank}, Receive:")
        print(out)


if __name__ == "__main__":
    # test_scatter_tensor()
    # test_all_to_all_single()
    # test_broadcast()
    # test_gather_into_tensor()
    # test_send_receive()
    test_send_receive_2()