import time, sys
import numpy as np
import mindspore as ms
from mindspore import context
from mindspore.ops import functional as F

context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')

func_type = sys.argv[1]


def matmul(x, y, tx=False, ty=False):
    op_ = ms.ops.MatMul(tx, ty)
    return op_(x, y)


matmul_op = ms.ops.MatMul()


def matmul_defined(x, y):
    return matmul_op(x, y)

# np.random.seed(0)
x = np.random.normal(size=(3, 4))
x = ms.Tensor(x, dtype=ms.float16)
y = np.random.normal(size=(4, 3))
y = ms.Tensor(y, dtype=ms.float16)

z = matmul(x, y)

count = int(sys.argv[2])
if func_type != 'defined':
    start_t = time.time();
    for _ in range(count):
        # z = matmul(x, y)
        F.matmul(x, y, False, False)

    total_t = time.time() - start_t

    print(f"matmul count = {count}, toatl time = {total_t}, one time = {total_t / count}")

if func_type != 'defined':
    exit()

start_t = time.time()
for _ in range(count):
    z = matmul_defined(x, y)

total_t = time.time() - start_t

print(f"matmul_defined count = {count}, toatl time = {total_t}, one time = {total_t / count}")
