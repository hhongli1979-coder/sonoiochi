import os
import sys
import numpy as np
import mindspore as M
import mindspore.nn as nn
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
        bias_init = M.Tensor(np.random.randn(CHANNELS), M.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = nn.LayerNorm((CHANNELS,HEIGHT,WIDTH),begin_norm_axis=1, begin_params_axis=1)
        self.mean = P.ReduceMean(keep_dims=False)
        #self.flatten = P.Flatten()

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        x = self.layer(x)
        x = self.mean(x, (2, 3))
        #x = self.flatten(x)
        return x

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)
n = SingleLayer()
x=M.Tensor(np.random.randn(BATCH,CHANNELS,HEIGHT,WIDTH), M.float32)
output = n(x)
label=M.Tensor(np.random.normal(0., 1., output.shape), M.float32)
print(label.shape)

epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=1e-2, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x,label, file_name="layer_norm_train", file_format='MINDIR')
export(n, x, file_name="layer_norm_inf", file_format='MINDIR')

saveInOut("../train_io/layer_norm", x, label, n, net, epoch=epoch_num)
print("after InOut")
createCalibOutputFile("../train_io/layer_norm", x, n, "7", 2, BATCH, 3, 1, 1) 

