import numpy as np
import pytest
from mindspore import Parameter
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor

f_squeeze_1 = P.Squeeze(1)
f_indexadd_0 = P.IndexAdd(axis=0)
f_batchmatmul = P.BatchMatMul()

#multiply kernels calculate result
def multiply_kernel_calcluate(jacobian, indices, res):
    j_plain = F.reshape(jacobian, (jacobian.shape[0], jacobian.shape[1], -1))
    jtj_s = f_batchmatmul(F.transpose(j_plain, (1, 2, 0)), F.transpose(j_plain, (1, 0, 2)))
    res = Parameter(res)
    f_indexadd_0(res, f_squeeze_1(indices), jtj_s)
    return res

#multiply kernels fusion calculate result
def multiply_kernel_fusion_calcluate(jacobian, indices, res):
    temp = P.JacobiBlockJtJ()(jacobian, indices, res)
    return temp

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_kernel_fusion_result():
    jacobian = Tensor(np.ones([2, 4, 1, 3]).astype(np.float32))
    indices = Tensor(np.ones([4, 1]).astype(np.int32))
    res = Tensor(np.zeros([6, 3, 3]).astype(np.float32))

    standard_res = multiply_kernel_calcluate(jacobian, indices, res)
    fusion_res = multiply_kernel_fusion_calcluate(jacobian, indices, res)
    assert np.allclose(standard_res.asnumpy(), fusion_res.asnumpy(), 0.001, 0.001)
