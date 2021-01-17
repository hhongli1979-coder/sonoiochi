import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap

from mini_alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

batch = 16
# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])


# Mini alexnet is designed for MNIST data
number_of_classes = 10
network = AlexNet(phase='test')

x = M.Tensor(np.ones([batch, 1, 32, 32]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([batch,number_of_classes]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.Adam(network.trainable_params(), learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
net = TrainWrap(network, loss_fn, optimizer)

export(net, x, label, file_name="mini_alexnet_train", file_format='MINDIR')

saveInOut("../train_io/mini_alexnet", x, label, network, net, epoch=epoch_num)
createCalibOutputFile("../train_io/mini_alexnet", x, network, "36",2 , batch, number_of_classes, 1, 1)  # output size = batch*num_of_classes

