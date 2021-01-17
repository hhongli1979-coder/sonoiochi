import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile

from one_net import oneNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)


number_of_classes = 20
network = oneNet()

x = M.Tensor(np.ones([2, 3, 32, 32]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([2,number_of_classes]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(network), optimizer="Adam")

export(net, x, label, file_name="one_net_train", file_format='MINDIR')

saveInOut("../train_io/one_net", x, label, network, net)
createCalibOutputFile("../train_io/one_net", x, network, "65", 2, 2, number_of_classes, 1, 1)  # output size = batch*num_of_classes

