import numpy as np
import mindspore
import mindspore.ops as P
from mindspore import Tensor, ms_function
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import context

from tools import *

size = 5000000

context.set_context(device_target="CPU")
context.set_context(mode=context.GRAPH_MODE)
context.set_context(enable_graph_kernel=True)


@timer
def matmul_biasadd_fusion(x1: Tensor, x2: Tensor, bias: Tensor) -> Tensor:
    matmul = P.MatMul()
    biasadd = P.BiasAdd()
    output = matmul(x1, x2)
    output = biasadd(output, bias)
    return output


class MulAddFusion(nn.Cell):
    def __init__(self):
        super(MulAddFusion, self).__init__()
        self.add = P.Add()
        self.mul = P.Mul()

    def construct(self, x):
        a = self.mul(x, 2.0)
        res = self.add(a, 1.0)
        return res


class DenseFusion(nn.Cell):
    def __init__(self):
        super(DenseFusion, self).__init__()
        self.matmul = P.MatMul()
        self.biasadd = P.BiasAdd()

    def construct(self, x1, x2, bias):
        x = self.matmul(x1, x2)
        x = self.biasadd(x, bias)
        return x


if __name__ == '__main__':
    # x1 = Tensor(input_data=np.ones(shape=[size, 3]), dtype=mstype.float32)
    # x2 = Tensor(input_data=np.ones(shape=[3, 4]), dtype=mstype.float32)
    # bias = Tensor(input_data=np.random.random(4).reshape((4,)), dtype=mstype.float32)
    #
    # model = DenseFusion()
    # for _ in range(5):
    #     s = time.time()
    #     output = model(x1, x2, bias)
    #     e = time.time()
    #     print(f'time cost: {e - s}')
    #
    # matmul_biasadd_fusion(x1, x2, bias)

    x = Tensor(input_data=np.ones((size, 4)).astype(np.float32))
    model = MulAddFusion()
    out = model(x)
    print(out)

