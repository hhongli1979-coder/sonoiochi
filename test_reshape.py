import numpy as np
import mindspore as ms
from mindspore import Tensor
import mindspore.ops.auto_generate.gen_pyboost_func as AG
from mindspore.common.api import _pynative_executor


input = Tensor(np.ones([100, 100]))

# warm up
for _ in range(10):
    output = AG.reshape(input, (10, 10, 10, 10))
    output.asnumpy()


for _ in range(1000):
    output = AG.reshape(input, (10, 10, 10, 10))
_pynative_executor.sync()
