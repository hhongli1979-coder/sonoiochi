"""Image Cascade Network"""
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from .segbase import SegBaseModel
# from torchsummary import summary

import mindspore.nn as nn
import mindspore.ops as ops
from models.segbase import SegBaseModel
from utils.loss import ICNetLoss
import mindspore as ms

__all__ = ['ICNet', 'get_icnet', 'get_icnet_resnet50_citys',
           'get_icnet_resnet101_citys', 'get_icnet_resnet152_citys']


class ICNet(SegBaseModel):
    """Image Cascade Network"""

    def __init__(self, nclass=19, backbone='resnet50', pretrained_base=True):
        super(ICNet, self).__init__(nclass, backbone, pretrained_base=pretrained_base)
        self.conv_sub1 = nn.SequentialCell(
            _ConvBNReLU(3, 32, 3, 2),
            _ConvBNReLU(32, 32, 3, 2),
            _ConvBNReLU(32, 64, 3, 2)
        )

        self.ppm = PyramidPoolingModule()

        self.head = _ICHead(nclass)

        self.loss = ICNetLoss()

        self.__setattr__('exclusive', ['conv_sub1', 'head'])

    def construct(self, x):
        # height, width = x.shape[2:]
        # sub 1
        x_sub1 = self.conv_sub1(x)

        # sub 2
        resize_bilinear = nn.ResizeBilinear()
        x_sub2 = resize_bilinear(x, size=(360, 360))
        _, x_sub2, _, _ = self.base_forward(x_sub2)

        # sub 4
        x_sub4 = resize_bilinear(x, size=(180, 180))
        _, _, _, x_sub4 = self.base_forward(x_sub4)
        # add PyramidPoolingModule
        x_sub4 = self.ppm(x_sub4)

        # yy = y
        outputs = self.head(x_sub1, x_sub2, x_sub4)

        return outputs


class PyramidPoolingModule(nn.Cell):#金字塔池化模块，通过
    def __init__(self, pyramids=None):
        super(PyramidPoolingModule, self).__init__()
        if pyramids is None:
            pyramids = [1, 2, 3, 6]
        self.pyramids = pyramids

    def construct(self, input):
        resize_bilinear = nn.ResizeBilinear()
        feat = input
        height, width = input.shape[2:]
        avgpool = ops.ReduceMean(keep_dims=True)
        for bin_size in self.pyramids:#不同尺度的平均池化------待修改
            x = avgpool(input, (2, 3))#
            x = resize_bilinear(x, size=(height, width), align_corners=True)
            feat = feat + x
        return feat


class _ICHead(nn.Cell):
    def __init__(self, nclass, norm_layer=nn.BatchNorm2d, **kwargs):
        super(_ICHead, self).__init__()
        # self.cff_12 = CascadeFeatureFusion(512, 64, 128, nclass, norm_layer, **kwargs)
        self.cff_12 = CascadeFeatureFusion(128, 64, 128, nclass, norm_layer, **kwargs)
        self.cff_24 = CascadeFeatureFusion(2048, 512, 128, nclass, norm_layer, **kwargs)

        self.conv_cls = nn.Conv2d(128, nclass, 1, has_bias=False)

    def construct(self, x_sub1, x_sub2, x_sub4):
        outputs = list()
        x_cff_24, x_24_cls = self.cff_24(x_sub4, x_sub2)
        outputs.append(x_24_cls)
        # x_cff_12, x_12_cls = self.cff_12(x_sub2, x_sub1)
        x_cff_12, x_12_cls = self.cff_12(x_cff_24, x_sub1)
        outputs.append(x_12_cls)

        resize_bilinear = nn.ResizeBilinear()
        up_x2 = resize_bilinear(x_cff_12, size=(int(x_cff_12.shape[2]*2), int(x_cff_12.shape[3]*2)), align_corners=True)
        up_x2 = self.conv_cls(up_x2)
        outputs.append(up_x2)
        up_x8 = resize_bilinear(up_x2, size=(int(up_x2.shape[2]*2), int(up_x2.shape[3]*2)), align_corners=True)#scale_factor=4,
        outputs.append(up_x8)
        # 1 -> 1/4 -> 1/8 -> 1/16
        outputs.reverse()

        return outputs


class _ConvBNReLU(nn.Cell):#通过
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, padding=1, dilation=1,
                 groups=1, norm_layer=nn.BatchNorm2d, bias=False, **kwargs):
        super(_ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, pad_mode='pad', padding=2, dilation=2, group=1, has_bias=False)
        self.bn = norm_layer(out_channels)
        self.relu = nn.ReLU()

    def construct(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class CascadeFeatureFusion(nn.Cell):#通过
    """CFF Unit"""

    def __init__(self, low_channels, high_channels, out_channels, nclass, norm_layer=nn.BatchNorm2d, **kwargs):
        super(CascadeFeatureFusion, self).__init__()
        self.conv_low = nn.SequentialCell(
            nn.Conv2d(low_channels, out_channels, 3, pad_mode='pad', padding=2, dilation=2, has_bias=False),
            norm_layer(out_channels)
        )
        self.conv_high = nn.SequentialCell(
            nn.Conv2d(high_channels, out_channels, kernel_size=1, has_bias=False),
            norm_layer(out_channels)
        )
        self.conv_low_cls = nn.Conv2d(out_channels, nclass, kernel_size=1, has_bias=False)

    def construct(self, x_low, x_high):
        resize_bilinear = nn.ResizeBilinear()
        x_low = resize_bilinear(x_low, size=(int(x_high.shape[2]), int(x_high.shape[3])), align_corners=True)
        x_low = self.conv_low(x_low)
        print(x_low)
        x_high = self.conv_high(x_high)
        x = x_low + x_high
        relu = ms.nn.ReLU()
        x = relu(x)
        x_low_cls = self.conv_low_cls(x_low)

        return x, x_low_cls


if __name__ == '__main__':
    # #img = torch.randn(1, 3, 256, 256)
    # model = get_icnet_resnet50_citys()
    # #outputs = model(img)

    # inputs = torch.randn(1, 3, 720, 720)
    # with torch.no_grad():
    #     outputs = model(inputs)
    # print(len(outputs))		 # 3
    # print(outputs[0].size()) # torch.Size([1, 19, 200, 200])
    # print(outputs[1].size()) # torch.Size([1, 19, 100, 100])
    # print(outputs[2].size()) # torch.Size([1, 19, 50, 50])
    # print(outputs[3].size()) # torch.Size([1, 19, 50, 50])
    import mindspore as ms

    # shape1 = (3, 2048, 180, 180)
    # shape2 = (3, 512, 360, 360)
    # shape3 = (3, 64, 720, 720)
    # stdnormal = ms.ops.StandardNormal(seed=2)
    # img1 = stdnormal(shape1)
    # img2 = stdnormal(shape2)
    # img3 = stdnormal(shape3)
    # # print(img.shape)
    # print('--------------------------------------------------------')
    # model = _ICHead(nclass=19)
    # output = model(img3, img2, img1)
    # print(output[0].shape, output[1].shape, output[2].shape, output[3].shape)
    # pass
    shape = (3, 3, 720, 720)
    shape2 = (3, 720, 720)
    stdnormal = ms.ops.StandardNormal(seed=2)
    img = stdnormal(shape)
    mask = stdnormal(shape2)
    print(img.shape)
    module = ICNet()
    output = module(img)
    print(output[0].shape, output[1].shape, output[2].shape, output[3].shape)
    # for m in module.parameters_and_names():
    # print(output)
    #     print(m)

