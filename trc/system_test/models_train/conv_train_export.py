import sys
import os
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.train.serialization import export
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore import amp

from train_utils import saveInOut, TrainWrap


BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 2, 2

class SingleLayer(nn.Cell):
    def __init__(self, layer, channels):
        super().__init__()
        self.layer = layer
        self.flatten = P.Flatten()

    def construct(self, x):
        x = self.layer(x)
        x = self.flatten(x)
        return x


M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)


n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 1, has_bias=False, weight_init='normal'), CHANNELS)
# n = SingleLayer(nn.Conv2d(CHANNELS, CHANNELS, 3, group=CHANNELS, has_bias=False, weight_init='normal'), CHANNELS)

x = M.Tensor(np.random.normal(0., 0.5, (BATCH,CHANNELS,HEIGHT,WIDTH)), mstype.float32)
optimizer = M.nn.SGD(n.trainable_params())

# output = n(x)
# print("output.shape: " ,output.shape, output.dtype)
label = M.Tensor(np.random.normal(0., 1., (2,CHANNELS*HEIGHT*WIDTH)), mstype.float32)
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)

if '-o' in sys.argv:
    net = amp.build_train_network(n, optimizer, loss_fn, level="O2", loss_scale_manager=None) 
    name = "conv_mix_precision"
else:
    net = TrainWrap(n, loss_fn, optimizer)
    name = "conv"
    
export(net, x, label, file_name=name + "_train", file_format='MINDIR')
saveInOut("../train_io/" + name, x, label, n, net, sparse=False, epoch=1)

