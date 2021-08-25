import numpy as np
import pytest
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor

f_batchmatmul = P.BatchMatMul()

#multiply kernels calculate result
def multiply_kernel_calcluate(p, r, res):
    res = F.reshape(f_batchmatmul(p, F.reshape(r, (r.shape[0], -1, 1))), (r.shape))
    return res

#multiply kernels fusion calculate result
def multiply_kernel_fusion_calcluate(p, r):
    temp = P.ListRightMultiply()(p, r)
    return temp

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_kernel_fusion_result():
    p = Tensor(np.ones([2, 3, 3]).astype(np.float32))
    r = Tensor(np.ones([2, 3]).astype(np.float32))
    res = Tensor(np.ones([2, 3]).astype(np.float32))

    standard_res = multiply_kernel_calcluate(p, r, res)
    fusion_res = multiply_kernel_fusion_calcluate(p, r)
    assert np.allclose(standard_res.asnumpy(), fusion_res.asnumpy(), 0.001, 0.001)
