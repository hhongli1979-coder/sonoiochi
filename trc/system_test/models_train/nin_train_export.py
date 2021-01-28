import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
import os

from NetworkInNetwork import NiN

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

batch = 2

n = NiN(num_classes=10)

x=M.Tensor(np.random.randn(batch,3,32,32), M.float32)
label = M.Tensor(np.zeros([batch, 10]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=5e-4, nesterov=True, loss_scale=0.9)

net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="nin_train", file_format='MINDIR')


saveInOut("../train_io/nin", x, label, n, net, epoch=epoch_num)
createCalibOutputFile("../train_io/nin", x, n, "44", 2, batch, 10, 1, 1)  # output size = batch*num_of_classes