import numpy as np
import pytest
from mindspore import Parameter
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor

f_squeeze_1 = P.Squeeze(1)
f_indexadd_0 = P.IndexAdd(axis=0)

#multiply kernels calculate result
def multiply_kernel_calcluate(jacobian, residual, indice, res):
    vshape = [i for i in jacobian.shape[2:]]
    j = F.reshape(jacobian, (jacobian.shape[0], jacobian.shape[1], -1))
    j = F.transpose(j, (1, 0, 2))
    r = F.reshape(residual, (residual.shape[0], residual.shape[1], -1))
    r = P.BroadcastTo(j.shape)(r)
    jr = F.reduce_sum(F.mul(j, r), axis=1)
    vshape.insert(0, jr.shape[0])
    res = Parameter(res)
    index = f_squeeze_1(indice)
    f_indexadd_0(res, index, jr)
    return res

#multiply kernels fusion calculate result
def multiply_kernel_fusion_calcluate(indice, residual, jacobian, res):
    temp = P.JacobiLeftMultiply()(indice, residual, jacobian, res)
    index = f_squeeze_1(indice)
    res = Parameter(res)
    f_indexadd_0(res, index, temp)
    return res

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_kernel_fusion_result():
    jacobian = Tensor(np.ones([2, 4, 1, 3]).astype(np.float32))
    residual = Tensor(np.ones([4, 2]).astype(np.float32))
    indice = Tensor(np.ones([4, 1]).astype(np.int32))
    res = Tensor(np.zeros([6, 3]).astype(np.float32))

    standard_res = multiply_kernel_calcluate(jacobian, residual, indice, res)
    fusion_res = multiply_kernel_fusion_calcluate(indice, residual, jacobian, res)
    assert np.allclose(standard_res.asnumpy(), fusion_res.asnumpy(), 0.001, 0.001)
