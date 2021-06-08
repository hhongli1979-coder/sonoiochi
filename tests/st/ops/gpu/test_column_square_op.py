import numpy as np
import pytest
from mindspore import Parameter
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor

f_squeeze_1 = P.Squeeze(1)
f_indexadd_0 = P.IndexAdd(axis=0)

#multiply kernels calculate result
def multiply_kernel_calcluate(indices, jacobian, jacobian_scale):
    jacobian_square = F.reduce_sum(F.mul(jacobian, jacobian), axis=0)
    jacobian_scale = Parameter(jacobian_scale)
    f_indexadd_0(jacobian_scale, f_squeeze_1(indices), f_squeeze_1(jacobian_square))
    return jacobian_scale

#multiply kernels fusion calculate result
def multiply_kernel_fusion_calcluate(indices, jacobian, jacobian_scale):
    temp = P.ColumnSquare()(indices, jacobian, jacobian_scale)
    return temp

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_kernel_fusion_result():
    jacobian = Tensor(np.ones([2, 4, 1, 3]).astype(np.float32))
    indices = Tensor(np.ones([4, 1]).astype(np.int32))
    res = Tensor(np.zeros([6, 3]).astype(np.float32))

    standard_res = multiply_kernel_calcluate(indices, jacobian, res)
    fusion_res = multiply_kernel_fusion_calcluate(indices, jacobian, res)
    assert np.allclose(standard_res.asnumpy(), fusion_res.asnumpy(), 0.001, 0.001)
