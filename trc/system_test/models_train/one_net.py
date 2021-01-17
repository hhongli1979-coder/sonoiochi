import mindspore.nn as nn
from mindspore.ops import operations as P

def conv(in_channels, out_channels, kernel_size, stride=1, padding=0, pad_mode="valid", has_bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                     has_bias=has_bias, pad_mode=pad_mode)

def fc_with_initialize(input_channels, out_channels, has_bias=True):
    return nn.Dense(input_channels, out_channels, has_bias=has_bias)

class AdaptiveAvgPool(nn.Cell):
    def __init__(self, output_size=None):
        super(AdaptiveAvgPool, self).__init__()
        self.mean = P.ReduceMean(keep_dims=True)
        self.output_size = output_size

    def construct(self, x):
        return self.mean(x, (2,3)) ## This is not a general case

class oneNet(nn.Cell):
    """
    onenet
    """
    def __init__(self, num_classes=10, channel=3, include_top=True):
        super(oneNet, self).__init__()
        self.conv1 = conv(channel, 12, 11, stride=2, pad_mode="same", has_bias=True)
        self.conv2 = conv(12, 20, 3, pad_mode="same", has_bias=True)
        self.relu = P.ReLU()
        self.leakyRelu = nn.LeakyReLU()
        self.leakyRelu2 = nn.LeakyReLU(alpha=1.2)
        self.max_pool2d = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='valid')
        self.include_top = include_top
        self.sigmoid = nn.Sigmoid()
        self.bn1 = nn.BatchNorm2d(20, eps=0.001)
        self.hswish = nn.HSwish()
        self.avg_pool = AdaptiveAvgPool(output_size=(1,1))
        self.avg_pool2d = nn.AvgPool2d(kernel_size=2)
        self.relu6 = nn.ReLU6()
        self.hsigmoid = nn.HSigmoid()
        test_paddings = ((0, 0), (0, 0))
        self.pad = nn.Pad(mode='CONSTANT', paddings=test_paddings)
        if self.include_top:
            dropout_ratio = 1.0
            self.flatten = nn.Flatten()
            self.fc1 = fc_with_initialize(20*3*3, 1024)
            self.fc2 = fc_with_initialize(20, 20)
            self.fc3 = fc_with_initialize(1024, num_classes)
            self.dropout = nn.Dropout(dropout_ratio)

    def construct(self, x):
        """define network"""
        x = self.conv1(x)
        x = self.relu(x)
        x = self.relu6(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.leakyRelu(x)
        x = self.hsigmoid(x)
        x = self.avg_pool2d(x)
        x = self.bn1(x)
        x = self.avg_pool(x)
        if not self.include_top:
            return x
        x = self.flatten(x)
        x = self.sigmoid(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.pad(x)    
        x = self.hswish(x)
        x = self.leakyRelu2(x)
        return x

