import mindspore.nn as nn
from mindspore.ops import operations as P

class MobileNet(nn.Cell):
    def __init__(self):
        super(MobileNet, self).__init__()

        def conv_bn(inp, oup, stride):
            return nn.SequentialCell(
                nn.Conv2d(in_channels=inp, out_channels=oup, kernel_size=3, stride=stride, pad_mode='pad', padding=1, has_bias=False),
                nn.BatchNorm2d(num_features=oup),
                nn.LeakyReLU()
            )

        def conv_dw(inp, oup, stride):
            return nn.SequentialCell(
                nn.Conv2d(in_channels=inp, out_channels=inp, kernel_size=3, stride=stride, pad_mode='pad', padding=1, group=inp, has_bias=False),
                nn.BatchNorm2d(num_features=inp),
                nn.ReLU(),

                nn.Conv2d(in_channels=inp, out_channels=oup, kernel_size=1, stride=1, pad_mode='pad', padding=0, has_bias=False),
                nn.BatchNorm2d(num_features=oup),
                nn.ReLU(),
            )

        self.model = nn.SequentialCell(
            conv_bn(  1,  32, 2), 
            conv_dw( 32,  64, 1),
            conv_dw( 64, 128, 2),
            # conv_dw(128, 128, 1),
            # conv_dw(128, 256, 2),
            # conv_dw(256, 256, 1),
            # conv_dw(256, 512, 2),
            # conv_dw(512, 512, 1),
            # conv_dw(512, 512, 1),
            # conv_dw(512, 512, 1),
            # conv_dw(512, 512, 1),
            # conv_dw(512, 512, 1),
            # conv_dw(512, 1024, 2),
            # conv_dw(1024, 1024, 1),
            nn.AvgPool2d(7),
        )
        self.fc = nn.Dense(128 * 4, 10)

    def construct(self, x):
        x = self.model(x)
        x = P.Reshape()(x, (-1, 128 * 4))
        x = self.fc(x)
        return x
        

