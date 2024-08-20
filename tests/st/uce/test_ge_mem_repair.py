import mindspore as ms
from mindspore import Tensor, nn
from mindspore._c_expression import pa_remapped
import numpy as np
import os

def test_clean_tdt_channel():
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend')
    ms.set_context(jit_level='O2')

    ge_mem_file = "ge_mem_info.txt"
    os.system(f'rm -f {ge_mem_file}')
    os.environ['MS_DEV_GE_MEM_INFO'] = ge_mem_file

    net = nn.Conv2d(120, 240, 4, has_bias=False, weight_init='normal')
    x = Tensor(np.ones([1, 120, 1024, 640]), ms.float32)
    output = net(x)
    print(output.asnumpy().shape)

    with open(ge_mem_file, 'r') as f:
        lines = f.readlines()
        print(lines)

    if len(lines) < 0:
        print(f'content of file {ge_mem_file} is empty')
        return

    print('--------------call pa_remapped')
    mem_info = lines[0].split()
    va = int(mem_info[0])
    size = int(mem_info[1])
    print(f'va={va}, len={size} type={mem_info[2]}')
    val = pa_remapped(va, size)
    print(f'pa_remapped return {val}')

    va = va - size
    print(f'va={va}, len={size} type={mem_info[2]}')
    val = pa_remapped(va, size)
    print(f'pa_remapped return {val}')
