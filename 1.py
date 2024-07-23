import mindspore
import numpy as np
from mindspore import Tensor, ops
from mindspore import jit, context, Symbol


context.set_context(save_graphs=2,save_graphs_path="./ts1")
@jit(mode="PIJit")
# context.set_context(save_graphs=2,save_graphs_path="./t2")
# @jit(mode="PSJit")
def f1(x1, x2):
    output = ops.Concat(1)((x1, x2))
    shape = ops.Shape()(output)
    # s1 = shape[1]
    s1 = ops.tuple_getitem(shape, 1)
    # check = ops.Equal()(s1, 4)
    check = ops.operations.manually_defined.ScalarEq()(s1, 4)
    # shape = ops.shape(output)
    # output = ops.cat((x1, x2), 1)
    # if output.shape[1] == 4:
    # if shape[1] == 4:
    if check:
        return output + 2
    else:
        return output + 1

input_x1 = Tensor(np.array([[0, 1], [2, 1]]).astype(np.float32))
input_x2 = Tensor(np.array([[0, 1], [2, 1]]).astype(np.float32))

a = f1(input_x1 , input_x2 )
print(a)
print(a.shape)
b = f1(input_x1 , input_x2 )
print(b)
print(b.shape)

