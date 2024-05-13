import os
import numpy as np

import mindspore as ms
from mindspore import nn
from mindspore.communication import init
from mindspore.communication.comm_func import isend, irecv
from mindspore.communication.management import get_rank, get_group_size

np.random.seed(1)
ms.context.set_context(mode=ms.context.PYNATIVE_MODE, device_target="Ascend")
init()
rank = get_rank()
size = get_group_size()
if size % 2 != 0:
    raise RuntimeError("Group size should be divided by 2 exactly.")
x = np.ones([3, 3, 3, 3]).astype(np.float32) * 0.01 * (rank + 1)
x2 = np.ones([3, 3, 3, 3]).astype(np.float32)

class SendNet(nn.Cell):
    def __init__(self):
        super(SendNet, self).__init__()

    def construct(self, x):
        out = isend(x, rank+size//2)
        return out


class RecvNet(nn.Cell):
    def __init__(self):
        super(RecvNet, self).__init__()

    def construct(self, x):
        out = irecv(x, rank-size//2)
        return out


def test_send_recv():
    if rank < size / 2:
        _x = ms.Tensor(x)
        send_net = SendNet()
        output = send_net(_x)
    else:
        expect_output = np.ones([3, 3, 3, 3]).astype(np.float32) * 0.01 * (rank-size//2 + 1)
        _x2 = ms.Tensor(x2)
        recv_net = RecvNet()
        output = recv_net(_x2)

        diff = abs(output.asnumpy() - expect_output)
        error = np.ones(shape=output.shape) * 1.0e-5
        assert np.all(diff < error)
        assert expect_output.shape == output.shape

test_send_recv()