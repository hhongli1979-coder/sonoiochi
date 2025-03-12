
import os
import sys
import numpy as np
import mindspore
from mindspore import ops


def random_input(shape, dtype):
    return np.array(np.random.randn(*shape), dtype=dtype)


def test_launch_atb(op):
    mspath = os.getenv("MINDSPORE_HOME")
    print("mspath:", mspath)
    atb_home = os.getenv("ATB_HOME_PATH")
    include_paths = [
        atb_home + "/include",
    ]
    ldflags = f'-L{atb_home}/lib -l atb'
    src = [
        './atb_common.cpp',
        './operation_cache_compute.cpp',
    ]
    if op == 1:
        src.append('./reshape_and_cache.cpp')
    elif op == 2:
        src.append('./self_attention.cpp')
    elif op == 3:
        src.append('./paged_attention.cpp')
    elif op == 4:
        src.append('./rope.cpp')
    elif op == 5:
        src.append('./swiglu.cpp')
    elif op == 6:
        src.append('./rms_norm.cpp')
    elif op == 7:
        src.append('./group_topk.cpp')

    my_ops = ops.CustomOpBuilder("custom_atb", src, "Ascend", include_paths=include_paths, ldflags=ldflags).load()

    x = mindspore.tensor(random_input((4, 8), np.float32))
    print(x)
    if op == 1:
        my_ops.npu_reshapecache(x, x, x, x, x, 1, 2)
    elif op == 2:
        my_ops.npu_selfattention(x)
    elif op == 3:
        my_ops.npu_pagedattention(x)
    elif op == 4:
        my_ops.npu_rope(x, x, x, 1, x, True)
    elif op == 5:
        x = x[:, 2:]
        out = my_ops.npu_swiglu(x)
        print(out)
    elif op == 6:
        my_ops.npu_rms_norm(x)
    elif op == 7:
        x = x.astype(mindspore.float16)
        out = x
        out = my_ops.npu_group_topk(x, 1, 2, 1, out)
        print(out)


test_launch_atb(int(sys.argv[1]))
