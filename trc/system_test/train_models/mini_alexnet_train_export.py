import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile

from mini_alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# Mini alexnet is designed for MNIST data
number_of_classes = 10
network = AlexNet(phase='test')

x = M.Tensor(np.ones([2, 1, 32, 32]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([2,number_of_classes]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(network), optimizer="Adam")

export(net, x, label, file_name="mini_alexnet_train.mindir", file_format='MINDIR')

saveInOut("../train_io/mini_alexnet", x, label, network, net)
createCalibOutputFile("../train_io/mini_alexnet", x, network, "39", 2, 2, number_of_classes, 1, 1)  # output size = batch*num_of_classes

