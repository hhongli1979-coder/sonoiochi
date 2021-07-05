import numpy as np
import mindspore
import mindspore.ops as P
from mindspore import Tensor
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import context

from tools import *

size = 50000

context.set_context(device_target="CPU")
context.set_context(mode=context.GRAPH_MODE)
context.set_context(enable_graph_kernel=True)

@timer
def matmul_biasadd_fusion() -> Tensor:
    matmul = P.MatMul()
    biasadd = P.BiasAdd()

    x1 = Tensor(input_data=np.ones(shape=[size, 3]), dtype=mstype.float32)
    x2 = Tensor(input_data=np.ones(shape=[3, 4]), dtype=mstype.float32)
    bias = Tensor(input_data=np.random.random(4).reshape((4,)), dtype=mstype.float32)
    output = matmul(x1, x2)
    output = biasadd(output, bias)
    return output


if __name__ == '__main__':
    output = matmul_biasadd_fusion()
    print(f'{output[0]=}')
