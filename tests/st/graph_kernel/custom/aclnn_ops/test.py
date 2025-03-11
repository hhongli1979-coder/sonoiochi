
import os
import sys
import numpy as np
import mindspore
from mindspore import ops


def random_input(shape, dtype):
    return np.array(np.random.randn(*shape), dtype=dtype)


def test_launch_aclnn(op):
    mspath = os.getenv("MINDSPORE_HOME")
    print("mspath:", mspath)
    src = [
    ]
    if op == 1:
        src.append('./moe_finalize_routing_v2.cpp')

    my_ops = ops.CustomOpBuilder("custom_aclnn", src, "Ascend").load()

    # x = mindspore.tensor(random_input((4, 8), np.float32))
    if op == 1:
        # std: : vector < int64_t > expandedXShape = {3 * 2, 4}
        # std: : vector < int64_t > x1Shape = {3, 4}
        # std: : vector < int64_t > x2OptionalShape = {3, 4}
        # std: : vector < int64_t > biasShape = {2, 4}
        # std: : vector < int64_t > scalesShape = {3, 2}
        # std: : vector < int64_t > expandedExpertIdxShape = {3, 2}
        # std: : vector < int64_t > expandedRowIdxShape = {3 * 2}
        # out = my_ops.npu_moe_finalize_routing(x, x, x, x, x, x, x, 0)
        print(out)


test_launch_aclnn(int(sys.argv[1]))
