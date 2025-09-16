import mindspore as ms
import numpy as np
from mindspore import Tensor, nn, ops
from mindspore import context
from tests.mark_utils import arg_mark


class Net1(nn.Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.add = ops.Add()
        self.reshape = ops.Reshape()
        self.mul = ops.Mul()
        self.exp = ops.Exp()
    def construct(self, input0, input1):
        t0 = self.exp(input0)   # [1,12]
        t1 = self.reshape(t0, [12,1])  # [12,1]
        t2 = self.add(input1, 0.1)  # [12,1]
        t3 = self.mul(t2, t0)  # [12,12]
        t4 = self.mul(t3, t1)  # [12,12]
        return t4


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_reshape_fusion_1():
    """
    Feature: Reshape Fusion
    Description: test the functionality of reshape fusion
    Expectation: the result matches with expect
    """
    context.set_context(mode=context.GRAPH_MODE)
    context.set_context(jit_level="O1")
    context.set_context(graph_kernel_flags="--enable_cluster_ops=Reshape")
    net = Net1()
    np_input_0 = np.random.random((1, 12)).astype(np.float32)
    np_input_1 = np.random.random((12, 1)).astype(np.float32)
    input_0 = Tensor(np_input_0, dtype=ms.float32)
    input_1 = Tensor(np_input_1, dtype=ms.float32)
    res = net(input_0, input_1)
    np_t0 = np.exp(np_input_0)
    np_t1 = np_t0.reshape([12, 1])
    np_t2 = np_input_1 + np.float32(0.1)
    np_t3 = np_t2 * np_t0
    np_res = np_t3 * np_t1
    assert np.allclose(res.asnumpy(), np_res, 1e-4, 1e-4)

