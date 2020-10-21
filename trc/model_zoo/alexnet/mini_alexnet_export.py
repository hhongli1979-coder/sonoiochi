import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

from mini_alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# Mini alexnet is designed for MNIST data
number_of_classes = 10
network = AlexNet()

network.set_train()
print("start")
predict = M.Tensor(np.ones([32, 1, 32, 32]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([32,number_of_classes]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(network))

print("end_train")
export(net, predict, label, file_name="mini_alexnet_tod.pb", file_format='MINDIR')
print("finish")

