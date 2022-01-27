import sys
import os
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.train.serialization import export
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore import amp
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer

from train_utils import saveInOut, TrainWrap


BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 2, 2

def saveT(t,file):
    x = t.asnumpy()
    x.tofile(file)


# x=M.Tensor(np.ones((32,3,224,224)), M.float32)
# label = M.Tensor(np.zeros([32, 10]).astype(np.float32))

# x = M.Tensor(np.random.normal(0., 0.5, (4,128)), mstype.float32)
# y = M.Tensor(np.random.normal(0., 0.5, (4,16)), mstype.float32)
x = M.Tensor(np.zeros((4,128)), mstype.float32)
y = M.Tensor(np.zeros((4,16)), mstype.float32)


label = M.Tensor(np.random.normal(0., 1., (2,CHANNELS*HEIGHT*WIDTH)), mstype.float32)
out = M.Tensor(np.random.normal(0., 0.5, (4,5)), mstype.float32)

saveT(x, "../train_io/albert_ad_infer.mindir4_input1.bin")
saveT(x, "../train_io/albert_ad_infer.mindir4_input2.bin")
saveT(x, "../train_io/albert_ad_infer.mindir4_input3.bin")
saveT(out, "../train_io/albert_ad_infer.mindir4_output1.bin")

saveT(y, "../train_io/albert_ad_train.mindir4_input1.bin")
saveT(y, "../train_io/albert_ad_train.mindir4_input2.bin")
saveT(y, "../train_io/albert_ad_train.mindir4_input3.bin")
saveT(y, "../train_io/albert_ad_train.mindir4_input4.bin")
saveT(out, "../train_io/albert_ad_train.mindir4_output1.bin")