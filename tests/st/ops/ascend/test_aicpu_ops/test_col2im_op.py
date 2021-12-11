import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
# from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation
from mindspore.mindspore.ops import operations as P
import torch

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")


class Col2Im(nn.Cell):
    def __init__(self, kernel_size=1, dilation=1, padding=1, stride=1):
        super(Col2Im, self).__init__()
        self.col2im = P.Col2Im(kernel_size=kernel_size,
                               dilation=dilation,
                               padding=padding,
                               stride=stride)

    def construct(self, x, output_size):
        return self.col2im(x, output_size)

    def gen_data_file(shape, dtype, rand_type, low, high):
        if rand_type == "randint":
            rand_data = np.random.randint(low, high, size=shape)
        else:
            rand_data = np.random.uniform(low, high, size=shape)
        if dtype == np.float32:
            data = np.array(rand_data, dtype=np.float32)
        elif dtype == np.float16:
            data = np.array(rand_data, dtype=np.float16)
        else:
            data = np.array(rand_data, dtype=dtype)
        return data

    def test_col2im(self):
        x_shape = [1, 16, 4]
        output_size = (2, 2)
        kernel_size = 2
        dilation = 2
        padding = 2
        stride = 2
        fold = torch.nn.Fold(output_size=output_size,
                             kernel_size=kernel_size,
                             dilation=dilation,
                             padding=padding,
                             stride=stride)
        a = self.gen_data_file(x_shape, np.float32, "uniform", -10000, 10000)
        x_tensor = torch.from_numpy(a.astype(np.float32))
        y_tensor = fold(x_tensor)
        expect = y_tensor.numpy()
        col2im = Col2Im(kernel_size=kernel_size,
                        dilation=dilation,
                        padding=padding,
                        stride=stride)
        output = col2im(x_tensor.reshape([1, 4, 4, 4]), output_size)
        assert (output.asnumpy() == expect).all()
