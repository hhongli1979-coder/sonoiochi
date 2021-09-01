import mindspore
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from src.config import yolact_plus_resnet50_config as cfg
import mindspore.ops as ops


class ResNetV1Fpn(nn.Cell):
    """
    Implements a general version of the FPN introduced in
    https://arxiv.org/pdf/1612.03144.pdf

    Parameters (in cfg.fpn):
        - num_features (int): The number of output features in the fpn layers.
        - interpolation_mode (str): The mode to pass to F.interpolate.
        - num_downsample (int): The number of downsampled layers to add onto the selected layers.
                                These extra layers are downsampled from the last selected layer.

    Args:
        - in_channels (list): For each conv layer you supply in the forward pass,
                              how many features will it have?
    """
    __constants__ = ['interpolation_mode', 'num_downsample', 'use_conv_downsample', 'relu_pred_layers',
                     'lat_layers', 'pred_layers', 'downsample_layers', 'relu_downsample_layers']

    def __init__(self, in_channels):
        # [src_channels[i] for i in self.selected_layers]
        # in_channels list:512,1024,2048
        super().__init__()
        self.zeros = ops.Zeros()
        self.resize_bilinear = nn.ResizeBilinear()
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=1, stride=2)
        self.shape0 = (69, 69)
        self.shape1 = (35, 35)
        self.shape2 = (18, 18)
        self.num_downsample = 1
        self.lat_layers = nn.CellList([
            nn.Conv2d(x, 256, kernel_size=1)
            for x in reversed(in_channels)
        ])

        # This is here for backwards compatability
        self.pred_layers = nn.CellList([
            nn.Conv2d(256, 256, kernel_size=3, pad_mode='same')
            for _ in in_channels
        ])

        if cfg['fpn']['use_conv_downsample']:
            self.downsample_layers = nn.CellList([
                nn.Conv2d(256, 256, kernel_size=3, pad_mode='same', stride=2)
                for _ in range(2)
            ])

        self.interpolation_mode = cfg['fpn']['interpolation_mode']
        self.use_conv_downsample = cfg['fpn']['use_conv_downsample']
        self.relu_downsample_layers = cfg['fpn']['relu_downsample_layers']
        self.relu_pred_layers = cfg['fpn']['relu_pred_layers']

    def construct(self, convouts):
        """
        Args:
            - convouts (list): A list of convouts for the corresponding layers in in_channels.
        Returns:
            - A list of FPN convouts in the same order as x with extra downsample layers if requested.
        """
        input = []
        input.append(convouts[1])
        input.append(convouts[2])
        input.append(convouts[3])
        out = []
        x = self.zeros((1), mindspore.float32)
        out.append(x)
        out.append(x)
        out.append(x)
        _x1 = self.lat_layers[0](input[2])
        x = x + _x1
        out[2] = x
        x = self.resize_bilinear(x, size=self.shape1)
        _x2 = self.lat_layers[1](input[1])
        x = x + _x2
        out[1] = x
        x = self.resize_bilinear(x, size=self.shape0)
        _x3 = self.lat_layers[2](input[0])
        x = x + _x3
        out[0] = x
        cur_idx = len(out)
        out[2] = self.pred_layers[0](out[2])
        out[2] = self.relu(out[2])
        out[1] = self.pred_layers[1](out[1])
        out[1] = self.relu(out[1])
        out[0] = self.pred_layers[2](out[0])
        out[0] = self.relu(out[0])
        out.append(self.downsample_layers[0](out[-1]))
        out.append(self.downsample_layers[1](out[-1]))
        return out
