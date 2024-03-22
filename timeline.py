import time

from mindspore._c_expression import _framework_profiler_step_start, _framework_profiler_step_end
from mindspore.common.api import _pynative_executor
from mindspore.ops.extend import add

import mindspore
from mindspore import Tensor

x = Tensor(1.0, mindspore.float32)
y = Tensor(2.0, mindspore.float32)

for _ in range(10):
    z = add(x, y)

_pynative_executor.sync()

_framework_profiler_step_start()

start = time.time()

for _ in range(1000):
    z = add(x, y)
_pynative_executor.sync()

end = time.time()
_framework_profiler_step_end()
print("Time: ", end - start)
