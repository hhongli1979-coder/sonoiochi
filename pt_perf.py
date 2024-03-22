import sys
import time

import numpy as np
import torch
import torch_npu

print(torch_npu.__file__)

op_name = sys.argv[1]

ops_dict = {
    "add": torch.add,
    "sub": torch.sub,
    "gelu": torch.nn.functional.gelu,
}

op = ops_dict[op_name]

if op_name == "add" or op_name == "sub":
    args = [
               torch.tensor(np.random.randn(100, 100, 100), dtype=torch.float32).npu()
           ] * 2
elif op_name == "gelu":
    args = [
        torch.tensor(np.random.randn(100, 100, 100), dtype=torch.float32).npu()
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
