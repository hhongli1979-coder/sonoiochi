import os
import sys
import numpy as np
from mindspore import Tensor, context, nn
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export, save_checkpoint, load_checkpoint
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
from mindspore import Tensor
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import TruncatedNormal, initializer

BATCH = 2
CHANNELS = 3
HEIGHT = 32
WIDTH = 32

class SingleLayer(nn.Cell):
    def __init__(self):
        super(SingleLayer, self).__init__()
        bias_init = Tensor(np.random.randn(CHANNELS), mstype.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = P.Acosh()
        self.flatten = P.Flatten()

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        x = self.layer(x)
        x = self.flatten(x)
        return x

context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
n = SingleLayer()

x = Tensor(np.random.normal(10., 1., (BATCH,CHANNELS,HEIGHT,WIDTH)), mstype.float32)
output = n(x)
label = Tensor(np.random.normal(0., 1., output.shape), mstype.float32)
print(label.shape)

epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = nn.SGD(n.trainable_params(), learning_rate=1e-2, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="acosh_train", file_format='MINDIR')
saveInOut("../train_io/acosh", x, label, n, net, epoch=epoch_num)
