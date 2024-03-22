import sys
import time

import numpy as np
import torch

input = torch.Tensor(np.ones([10, 10], np.float32)).npu()

op_name = sys.argv[1]

ops_dict = {
    "add": torch.add,
    "sub": torch.sub,
    "gelu": torch.nn.functional.gelu,
}

op = torch.add

if op_name == "add" or op_name == "sub":
    args = [
               torch.Tensor(np.random.randn(100, 100, 100), np.float32).npu()
           ] * 2
elif op_name == "gelu":
    args = [
        torch.Tensor(np.random.randn(100, 100, 100), np.float32).npu()
    ]

for _ in range(10):
    op(*args)
torch.npu.synchronize()

start = time.time()
for _ in range(1000):
    op(*args)
torch.npu.synchronize()
end = time.time()

print("Op: ", op_name)
print("PTA Cost: ", end - start)
