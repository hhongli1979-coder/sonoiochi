import os
from shutil import copyfile
import numpy as np

import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore as ms

context.set_context(mode=context.GRAPH_MODE, device_target="GPU")


class Net(nn.Cell):
    """Define Net of subtract"""

    def __init__(self):
        super(Net, self).__init__()
        self.subtract = ops.Sub()

    def construct(self, x_, y_):
        """construct subtract net"""
        return self.subtract(x_, y_)


def export_net():
    """Export subtract net of (x - y), and copy output model `tensor_sub.mindir` to directory ../sub/1"""
    x0 = [20, 21]
    y0 = [19, 97]
    x = np.array(x0).astype(np.float32)
    y = np.array(y0).astype(np.float32)
    sub = Net()
    output = sub(ms.Tensor(x), ms.Tensor(y))
    ms.export(sub, ms.Tensor(x), ms.Tensor(y), file_name='tensor_sub', file_format='MINDIR')
    dst_dir = '../sub/1'
    try:
        os.mkdir(dst_dir)
    except OSError:
        pass

    dst_file = os.path.join(dst_dir, 'tensor_sub.mindir')
    copyfile('tensor_sub.mindir', dst_file)
    print("copy tensor_sub.mindir to " + dst_dir + " success")

    print(f"x is {x}")
    print(f"y is {y}")
    print(f"output is {output.asnumpy()}")


if __name__ == "__main__":
    export_net()