import os
import sys
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile


class MobileNet(nn.Cell):
    def __init__(self):
        super(MobileNet, self).__init__()

        def conv_bn(inp, oup, stride):
            return nn.SequentialCell(
                nn.Conv2d(in_channels=inp, out_channels=oup, kernel_size=3, stride=stride, pad_mode='pad', padding=1, has_bias=False),
                # nn.BatchNorm2d(num_features=oup),
                nn.LeakyReLU()
            )

        def conv_dw(inp, oup, stride):
            return nn.SequentialCell(
                nn.Conv2d(in_channels=inp, out_channels=inp, kernel_size=3, stride=stride, pad_mode='pad', padding=1, group=inp, has_bias=False),
                # nn.BatchNorm2d(num_features=inp),
                nn.ReLU(),

                nn.Conv2d(in_channels=inp, out_channels=oup, kernel_size=1, stride=1, pad_mode='pad', padding=0, has_bias=False),
                # nn.BatchNorm2d(num_features=oup),
                nn.ReLU(),
            )

        self.model = nn.SequentialCell(
            conv_bn(  3,  32, 2), 
            conv_dw( 32,  64, 1),
            conv_dw( 64, 128, 2),
            conv_dw(128, 128, 1),
            conv_dw(128, 256, 2),
            conv_dw(256, 256, 1),
            conv_dw(256, 512, 2),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 1024, 2),
            conv_dw(1024, 1024, 1),
            nn.AvgPool2d(),
        )
        self.fc = nn.Dense(1024, 10)

    def construct(self, x):
        x = self.model(x)
        x = P.Reshape()(x, (-1, 1024))
        x = self.fc(x)
        return x

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = MobileNet()

x=M.Tensor(np.random.randn(32,3,32,32), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))

net = TrainStepWrap(NetWithLossClass(n), optimizer="SGD")


export(net, x, label, file_name="mobilenetv1_train.mindir", file_format='MINDIR')
print("finish export")

saveInOut("../train_io/mobilenetv1", x, label, n, net)
createCalibOutputFile("../train_io/mobilenetv1", x, n, "89", 2, 32, 10, 1, 1)  # output size = batch*num_of_classes
print("finish generate test IO")
