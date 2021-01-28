import mindspore.nn as nn
import numpy as np
from mindspore.common.initializer import TruncatedNormal
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype

def weight_init_ones(shape):
    """Weight init."""
    return Tensor(np.array(np.ones(shape).astype(np.float32) * 0.01).astype(np.float16))


def _BatchNorm2dInit(out_chls, momentum=0.1, affine=True, use_batch_statistics=False):
    """Batchnorm2D wrapper."""
    gamma_init = Tensor(np.array(np.ones(out_chls)).astype(np.float32))
    beta_init = Tensor(np.array(np.ones(out_chls) * 0).astype(np.float32))
    moving_mean_init = Tensor(np.array(np.ones(out_chls) * 0).astype(np.float32))
    moving_var_init = Tensor(np.array(np.ones(out_chls)).astype(np.float32))

    return nn.BatchNorm2d(out_chls, momentum=momentum, affine=affine, gamma_init=gamma_init,
                          beta_init=beta_init, moving_mean_init=moving_mean_init,
                          moving_var_init=moving_var_init, use_batch_statistics=use_batch_statistics)

def _conv(in_channels, out_channels, kernel_size=3, stride=1, padding=0, pad_mode='pad', use_bn=True, weights_update=False):
    """Conv2D wrapper."""
    shape = (out_channels, in_channels, kernel_size, kernel_size)
    weights = 'ones'
    layers = []
    conv = nn.Conv2d(in_channels, out_channels,
                     kernel_size=kernel_size, stride=stride, padding=padding,
                     pad_mode=pad_mode, weight_init=weights, has_bias=False)
    if not weights_update:
        conv.weight.requires_grad = False
    layers += [conv]
    if use_bn:
        layers += [_BatchNorm2dInit(out_channels)]
    #layers += [nn.BatchNorm2d(out_channels)]
    return nn.SequentialCell(layers)


def _fc(in_channels, out_channels):
    weight = _weight_variable()
    bias = _weight_variable()
    return nn.Dense(in_channels, out_channels, weight, bias)


class VGG16FeatureExtraction(nn.Cell):
    def __init__(self, weights_updata=False):
        super(VGG16FeatureExtraction, self).__init__()
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2, pad_mode="same")
        #self.max_pool_0 = nn.MaxPool2d(kernel_size=2,stride=1,pad_mode="same")
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv1_1 = _conv(in_channels=3, out_channels=64, kernel_size=3, padding=1)
        self.conv1_2 = _conv(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        # self.conv1 = nn.SequentialCell([self.conv1_1, self.relu, self.conv1_2, self.relu, self.max_pool])

        self.conv2_1 = _conv(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.conv2_2 = _conv(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        # self.conv2 = nn.SequentialCell([self.conv2_1, self.relu, self.conv2_2, self.relu, self.max_pool])

        self.conv3_1 = _conv(in_channels=128, out_channels=256, kernel_size=3, padding=1, weights_update=True)
        self.conv3_2 = _conv(in_channels=256, out_channels=256, kernel_size=3, padding=1, weights_update=True)
        self.conv3_3 = _conv(in_channels=256, out_channels=256, kernel_size=3, padding=1, weights_update=True)
        # self.conv3 = nn.SequentialCell([self.conv3_1, self.relu, self.conv3_2,
        #                                 self.relu, self.conv3_3, self.relu, self.max_pool])

        self.conv4_1 = _conv(in_channels=256, out_channels=512, kernel_size=3, padding=1, weights_update=True)
        self.conv4_2 = _conv(in_channels=512, out_channels=512, kernel_size=3, padding=1, weights_update=True)
        self.conv4_3 = _conv(in_channels=512, out_channels=512, kernel_size=3, padding=1, weights_update=True)
        # self.conv4 = nn.SequentialCell([self.conv4_1, self.relu, self.conv4_2, self.relu, self.conv4_3, self.relu])

        self.conv5_1 = _conv(in_channels=512, out_channels=512, kernel_size=3, padding=1, weights_update=True)
        self.conv5_2 = _conv(in_channels=512, out_channels=512, kernel_size=3, padding=1, weights_update=True)
        self.conv5_3 = _conv(in_channels=512, out_channels=512, kernel_size=3, padding=1, weights_update=True)
        self.cast = P.Cast()
        # self.conv5 = nn.SequentialCell([self.max_pool, self.conv5_1, self.relu, self.conv5_2,
        #                                 self.relu, self.conv5_3, self.relu])

#     @ms_function
    def construct(self, x):
        """
        :param x: shape=(B, 3, 224, 224)
        :return:
        """
        # f1 = self.conv1(x)
        # f2 = self.conv2(f1)
        # f3 = self.conv3(f2)
        # f4 = self.conv4(f3)
        # f5 = self.conv5(f4)
        x = self.cast(x, mstype.float32)
        x = self.conv1_1(x)
        x = self.relu(x)
        x = self.conv1_2(x)
        x = self.relu(x)
        x = self.max_pool(x)
        
        x = self.conv2_1(x)
        x = self.relu(x)
        x = self.conv2_2(x)
        x = self.relu(x)
        x = self.max_pool(x)

        x = self.conv3_1(x)
        x = self.relu(x)
        x = self.conv3_2(x)
        x = self.relu(x)
        x = self.conv3_3(x)
        x = self.relu(x)
        x = self.max_pool(x)

        x = self.conv4_1(x)
        x = self.relu(x)
        x = self.conv4_2(x)
        x = self.relu(x)
        x = self.conv4_3(x)
        x = self.relu(x)
        x = self.max_pool(x)

        x = self.conv5_1(x)
        x = self.relu(x)
        x = self.conv5_2(x)
        x = self.relu(x)
        x = self.conv5_3(x)
        x = self.relu(x)
        f5=x

        return f5


class VGG16Classfier(nn.Cell):
    def __init__(self):
        super(VGG16Classfier, self).__init__()
        self.flatten = P.Flatten()
        self.relu = nn.ReLU()
        self.fc1 = _fc(in_channels=7*7*512, out_channels=4096)
        self.fc2 = _fc(in_channels=4096, out_channels=4096)
        self.batch_size = 32
        # self.classifier = nn.SequentialCell(self.fc1, self.relu, self.fc2, self.relu)

    def construct(self, x):
        """
        :param x: shape=(B, 512, 7, 7)
        :return:
        """
        # x = self.flatten(x)
        x = reshape(x, (self.batch_size, 7*7*512))
        # x = self.classifier(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        return x


class VGG16(nn.Cell):
    def __init__(self):
        super(VGG16, self).__init__()
        self.feature_extraction = VGG16FeatureExtraction()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = VGG16Classfier()
        self.fc3 = _fc(in_channels=4096, out_channels=1000)

    def construct(self, x):
        """

        :param x: shape=(B, 3, 224, 224)
        :return: logits, shape=(B, 1000)
        """
        feature_maps = self.feature_extraction(x)
        feature5 = feature_maps[4]
        x = self.max_pool(feature5)
        x = self.classifier(x)
        x = self.fc3(x)
        return x

