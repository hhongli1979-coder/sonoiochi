import os
import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/alexnet/src/')
from alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# Alexnet is designed for ZQ data
number_of_classes = 10
network = AlexNet(phase='test')

x = M.Tensor(np.random.randn(2, 3, 224, 224).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([2,10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(network), optimizer="SGD")
#label = M.Tensor(np.zeros([2]).astype(np.int32))
# net = TrainStepWrap(NetWithLossClass(network, sparse=True), optimizer="SGD")

export(net, x, label, file_name="alexnet_train.mindir", file_format='MINDIR')
# print("finish export")

saveInOut("../train_io/alexnet", x, label, network, net)
createCalibOutputFile("../train_io/alexnet", x, network, "47", 2, 2, number_of_classes, 1, 1)  # output size = batch*num_of_classes
# print("finish generate test IO")
