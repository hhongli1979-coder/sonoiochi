import numpy as np
import pytest
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor

#multiply kernels calculate result
def multiply_kernel_calcluate(jacobian, residuals, indices, res):
    residual = residuals[indices]
    target_shape = [i for i in jacobian.shape]
    current_shape = [i for i in jacobian.shape]
    current_shape[0] = 1
    residual = P.BroadcastTo(tuple(target_shape))(F.reshape(residual, tuple(current_shape)))
    res += F.transpose(F.reduce_sum(F.reshape(F.mul(residual, jacobian),
                                              (jacobian.shape[0], jacobian.shape[1], -1)), axis=2), (1, 0))
    return res

#multiply kernels fusion calculate result
def multiply_kernel_fusion_calcluate(residual, jacobian, indices):
    temp = P.JacobiRightMultiply()(residual, jacobian, indices)
    return temp

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_kernel_fusion_result():
    jacobian = Tensor(np.ones([2, 4, 1, 3]).astype(np.float32))
    residual = Tensor(np.ones([7, 3]).astype(np.float32))
    indice = Tensor(np.ones([4, 1]).astype(np.int32))
    res = Tensor(np.zeros([4, 2]).astype(np.float32))

    standard_res = multiply_kernel_calcluate(jacobian, residual, indice, res)
    fusion_res = multiply_kernel_fusion_calcluate(residual, jacobian, indice)
    assert np.allclose(standard_res.asnumpy(), fusion_res.asnumpy(), 0.001, 0.001)
