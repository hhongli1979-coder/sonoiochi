#!/user/bin/python3

import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np
from mindspore import Tensor
from mindspore.ops import operations as P

class GlobalAvgPooling(nn.Cell):
    """
    Global avg pooling definition.

    Args:

    Returns:
        Tensor, output tensor.

    Examples:
        >>> GlobalAvgPooling()
    """

    def __init__(self):
        super(GlobalAvgPooling, self).__init__()
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.mean(x, (2, 3))
        return x

# NiN block
class NiN(nn.Cell):
    def __init__(self, num_classes=10, num_channel=3, include_top=True):
        super(NiN, self).__init__()
        self.size = ops.Size()
        self.block0 = nn.SequentialCell(
            # block 0
            nn.Conv2d(in_channels=num_channel, out_channels=192, kernel_size=5, stride=1, has_bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels=192, out_channels=160, kernel_size=1, stride=1, has_bias=True),
            nn.ReLU(),
            nn.Conv2d(in_channels=160, out_channels=96, kernel_size=1, stride=1, has_bias=True),
            nn.ReLU(),
            #nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same'),
            #nn.AvgPool2d(kernel_size=3, stride=2, pad_mode='same'),
            nn.Dropout(1.0)
        )
        self.block1 = nn.SequentialCell(
            # block 1
            nn.Conv2d(in_channels=96, out_channels=192, kernel_size=5, stride=1, has_bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1, stride=1, has_bias=True),
            nn.ReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1, stride=1, has_bias=True),
            nn.ReLU(),
            #nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same'),
            #nn.AvgPool2d(kernel_size=3, stride=2, pad_mode='same'),
            nn.Dropout(1.0)
        )
        self.block2 = nn.SequentialCell(
            # block 2
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, has_bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1, stride=1, has_bias=True),
            nn.ReLU(),
            nn.Conv2d(in_channels=192, out_channels=num_classes, kernel_size=1, stride=1, has_bias=True),
            nn.ReLU(),
            GlobalAvgPooling()
            #nn.AvgPool2d(kernel_size=8, stride=1, pad_mode='valid')
        )
        # flatten
        self.flatten = nn.Flatten()
        self._initialize_weights()

    def _initialize_weights(self):
        self.init_parameters_data()
        for _, m in self.cells_and_names():
            if isinstance(m, (nn.Conv2d)):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.set_data(Tensor(np.random.normal(0, np.sqrt(2. / n),
                                                          m.weight.data.shape).astype("float32")))
                if m.bias is not None:
                    m.bias.set_data(
                        Tensor(np.zeros(m.bias.data.shape, dtype="float32")))

    def construct(self, x):
        out = self.block0(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.flatten(out)
        
        return out




