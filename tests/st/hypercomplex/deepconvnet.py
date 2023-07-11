import importlib
from mindspore import nn
from mindspore.common.tensor import Tensor
from mindspore import ops as P


class DeepConvNet(nn.Cell):
    def __init__(self, ops: 'module'):
        super(DeepConvNet, self).__init__()
        importlib.import_module(ops.__name__)

        self.cbn1 = ops.ConvBn1d(1, 16, kernel_size=6, stride=2, padding=2, pad_mode='pad')
        self.avg_pool1 = ops.AvgPool1d(kernel_size=2, stride=2)
        paddings = ((0, 0), (0, 0), (0, 2)) if ops.__name__ == 'mindspore.nn' else ((0, 0), (0, 0), (0, 0), (0, 2))
        self.pad1 = nn.Pad(paddings, mode='CONSTANT')

        self.cbn2 = ops.ConvBn1d(16, 32, kernel_size=3, stride=2, padding=0)
        self.avg_pool2 = ops.AvgPool1d(kernel_size=2, stride=2)

        self.cbn3 = ops.ConvBn1d(32, 64, kernel_size=3, stride=1, padding=1, pad_mode='pad')
        self.avg_pool3 = ops.AvgPool1d(kernel_size=2, stride=2)

        self.cbn4 = ops.ConvBn1d(64, 64, kernel_size=3, stride=1, padding=1, pad_mode='pad')
        self.avg_pool4 = ops.AvgPool1d(kernel_size=2, stride=2)

        self.conv5 = ops.Conv1d(64, 128, kernel_size=3, stride=1, padding=1, pad_mode='pad')
        self.cbn6 = ops.ConvBn1d(128, 128, kernel_size=3, stride=1, padding=1, pad_mode='pad')
        self.avg_pool6 = ops.AvgPool1d(kernel_size=2, stride=2)

        self.fc1 = ops.Dense(4096, 1024)
        self.fc2 = nn.Dense(1024 if ops.__name__ == 'mindspore.nn' else 2048, 84)

        self.relu = ops.ReLU()

    def construct(self, x: Tensor) -> Tensor:
        x = self.cbn1(x)
        x = self.relu(x)
        x = self.avg_pool1(x)
        x = self.pad1(x)

        x = self.cbn2(x)
        x = self.relu(x)
        x = self.avg_pool2(x)

        x = self.cbn3(x)
        x = self.relu(x)
        x = self.avg_pool3(x)

        x = self.cbn4(x)
        x = self.relu(x)
        x = self.avg_pool4(x)

        x = self.conv5(x)
        x = self.relu(x)

        x = self.cbn6(x)
        x = self.relu(x)
        x = self.avg_pool6(x)

        sh = P.shape(x)
        sh = [x.shape[i] for i in range(P.rank(x) - 2)] + [-1]
        x = P.reshape(x, tuple(sh))
        x = self.fc1(x)
        x = self.relu(x)

        if P.rank(x) == 3:
            x = P.transpose(x, (1, 0, 2))
            x = P.reshape(x, (x.shape[0], -1))
        x = self.fc2(x)
        x = P.sigmoid(x)

        return x
