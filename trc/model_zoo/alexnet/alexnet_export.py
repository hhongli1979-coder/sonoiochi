import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

sys.path.append('../../../model_zoo/official/cv/alexnet/src/')
from alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# Alexnet is designed for ZQ data
number_of_classes = 10
network = AlexNet(phase='test')

network.set_train()
print("start")
predict = M.Tensor(np.ones([32, 3, 224, 224]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([32]).astype(np.int32))
net = TrainStepWrap(NetWithLossClass(network, sparse=True))
network.set_train(False)

print("end_train")
export(net, predict, label, file_name="alexnet_tod.pb", file_format='MINDIR')
print("finish")

