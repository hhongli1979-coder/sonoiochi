import numpy as np
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation
class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.addcdiv = P.Addcdiv()


    def construct(self, input_data_, input_x_, input_y_, value_):
        return self.addcdiv(input_data_, input_x_, input_y_, value_)

    def test_addcdiv(self):
        input_data_ = [[0.9977, 0.4997, 0.7680]].astype(np.float32)
        input_x_ = [[-0.0894], [ 1.0996], [ 0.3328]].astype(np.float32)
        input_y_ = [[ 0.2144,  0.2321, -1.5589]].astype(np.float32)
        value_ = 0.1
        expect = [[0.9560, 0.4611, 0.7737],
                    [1.5105, 0.9735, 0.6975],
                    [1.1529, 0.6431, 0.7467]]

        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        addcdiv = Net()
        output = addcdiv(Tensor(input_data_), Tensor(input_x_), Tensor(input_y_), value_)
        print(output)
        print(expect)
        assert (output.asnumpy() == expect).all()

if __name__ == '__main__':
    net = Net()
    net.test_addcdiv()