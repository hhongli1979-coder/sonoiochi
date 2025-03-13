import os
import numpy as np
import mindspore
from mindspore import ops

cur_path = os.getcwd()


class Net(mindspore.nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.npu_ops = ops.CustomOpBuilder("npu_ops", "npu_ops.cpp", backend="Ascend",
                                           ldflags=f"-L{cur_path}/out/lib64 -lascendc_kernels_npu").load()

    def construct(self):
        return


def testcase():
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
    net = Net()


if __name__ == "__main__":
    testcase()
