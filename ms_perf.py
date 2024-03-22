import sys
import time

import numpy as np
from mindspore._c_expression import _framework_profiler_step_start, _framework_profiler_step_end
from mindspore.common.api import _pynative_executor
from mindspore.ops import gelu
from mindspore.ops.extend import add, sub

import mindspore
from mindspore import Tensor

op_name = sys.argv[1]

mindspore.context.set_context(save_graphs_path=op_name)

ops_dict = {
    "add": add,
    "sub": sub,
    "gelu": gelu,
}

assert op_name in ops_dict

op = ops_dict[op_name]

if op_name == "add" or op_name == "sub":
    x = Tensor(np.random.randn(100, 100, 100), mindspore.float32)
    y = Tensor(np.random.randn(100, 100, 100), mindspore.float32)

elif op_name == "gelu":
    x = Tensor(np.random.randn(100, 100, 100), mindspore.float32)
    y = 'tanh'

for _ in range(10):
    z = op(x, y)

_pynative_executor.sync()

_framework_profiler_step_start()

start = time.time()

for _ in range(1000):
    z = op(x, y)
_pynative_executor.sync()

end = time.time()
_framework_profiler_step_end()

print("Op: ", op_name)
print("MINDSPORE Cost: ", end - start)

