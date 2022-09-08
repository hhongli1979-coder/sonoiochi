from signal import signal
import numpy as np
import mindspore.nn as nn
from mindspore import Tensor
import mindspore.context as context
import mindspore.common.dtype as mstype
from mindspore.common.parameter import Parameter
import mindspore.ops.operations.nn_ops as nn_ops
from mindspore.ops import operations as P
import mindspore.ops as ops
import pytest

class Net(nn.Cell):
    def __init__(self, use_locking=False):
        super(Net, self).__init__()
        self.SparseApplyAdagradDA = P.SparseApplyAdagradDA(use_locking)

    def construct(self, *x):
        return self.SparseApplyAdagradDA(*x)  


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_cast_graph():
    print("helloworld")
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    var = Parameter(Tensor(np.array([[1,2], [1,2]]).astype(np.float32)),  name="var")
    grad_accum = Parameter(Tensor(np.array([[2,1], [3,1]]).astype(np.float32)), name="grad_accum")
    grad_square_accum = Parameter(Tensor(np.array([[4,1], [5,1]]).astype(np.float32)), name="grad_square_accum")
    grad = Tensor(np.array([[5,1], [6,1]]).astype(np.float32))
    indices = Tensor(np.array([1, 1], dtype=np.int32))
    lr = Tensor(2, mstype.float32)
    l1 = Tensor(-1, mstype.float32)
    l2 = Tensor(1, mstype.float32)
    global_step=Tensor(1, mstype.int64)
    net = Net()
    output = net(var, grad_accum, grad_square_accum,
                                        grad, indices, lr, l1, l2, global_step)
    print('\n')
    print(output)
    grad_accum += grad
    grad_square_accum += grad * grad
    tmp_val = ops.Sign()(grad_accum) * (grad_accum - l1 * global_step)
    x_value = -1 * lr * tmp_val
    y_value = l2 * global_step * lr + ops.Sqrt()(grad_square_accum)
    var = x_value / y_value
    # print(var)
        #     >>> print(output)
        # [[-1.8956923 -1.1715728]
        #  [-2.1420605 -1.1715728]]

# @pytest.mark.level0
# @pytest.mark.platform_x86_gpu_training
# @pytest.mark.env_onecard
# def test_cast_pynative():
    
#     context.set_context(mode=context.PYNATIVE_MODE, device_target='GPU')
#     var = Tensor(np.array([[1,2], [1,2]]).astype(np.float32))
#     grad_accum = Tensor(np.array([[2,1], [3,1]]).astype(np.float32))
#     grad_square_accum = Tensor(np.array([[4,1], [5,1]]).astype(np.float32))
#     grad = Tensor(np.array([[5,1], [6,1]]).astype(np.float32))
#     indices = Tensor(np.array([0, 1], dtype=np.int32))
#     lr = Tensor(2, mstype.float32)
#     l1 = Tensor(-1, mstype.float32)
#     l2 = Tensor(1, mstype.float32)
#     global_step=Tensor(1, mstype.int64)
#     net = Net()
#     output = net(var, grad_accum, grad_square_accum,
#                                         grad, indices, lr, l1, l2, global_step)
#     print(output)
#     print(output.shape,"^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
#     except1 = [[-1.8956923 -1.1715728],[-2.1420605 -1.1715728]]
#     # np.testing.assert_almost_equal(output.asnumpy(), except1)
    