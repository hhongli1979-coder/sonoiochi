import numpy as np
import mindspore
import mindspore.ops as P
from mindspore import Tensor, ms_function
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import context

from tools import *

context.set_context(device_target="CPU")
context.set_context(mode=context.GRAPH_MODE)
context.set_context(enable_graph_kernel=True)


class MulAddFusion(nn.Cell):
    def __init__(self):
        super(MulAddFusion, self).__init__()
        self.mul = P.Mul()
        self.add = P.Add()

    def construct(self, x):
        out = self.mul(x, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        out = self.mul(out, x)
        out = self.add(out, 1)
        return out


class DenseFusion(nn.Cell):
    def __init__(self):
        super(DenseFusion, self).__init__()
        self.matmul = P.MatMul()
        self.biasadd = P.BiasAdd()

    def construct(self, x, bias):
        out = self.matmul(x, x)
        out = self.biasadd(out, bias)
        out = self.matmul(out, x)
        out = self.biasadd(out, bias)
        out = self.matmul(out, x)
        out = self.biasadd(out, bias)
        return out


@timer(5)
def matmul_biasadd_fusion_normal(x: Tensor, bias: Tensor):
    matmul = P.MatMul()
    biasadd = P.BiasAdd()
    output = matmul(x, x)
    output = biasadd(output, bias)
    output = matmul(output, x)
    output = biasadd(output, bias)
    output = matmul(output, x)
    output = biasadd(output, bias)
    return output


@timer
def matmul_biasadd_fusion_cell(x: Tensor, bias: Tensor):
    model = DenseFusion()
    for _ in range(5):
        s = time.time()
        output = model(x, bias)
        e = time.time()
        print(f'time cost: {e - s}, output shape: {output.shape}')


@timer
def mul_add_fusion_cell(x: Tensor):
    model = MulAddFusion()
    for _ in range(10):
        s = time.time()
        output = model(x)
        e = time.time()
        print(f'time cost: {e - s}, output shape: {output.shape}')


size = 5000

if __name__ == '__main__':
    x = Tensor(input_data=np.ones(shape=[size, size]), dtype=mstype.float32)
    bias = Tensor(input_data=np.random.random(size).reshape((size,)), dtype=mstype.float32)

    # matmul_biasadd_fusion_normal(x, bias)
    # matmul_biasadd_fusion_cell(x, bias)

    mul_add_fusion_cell(x)
