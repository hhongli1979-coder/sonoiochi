import os
import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/alexnet/src/')
from alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# Alexnet is designed for ZQ data
number_of_classes = 10
network = AlexNet(phase='test')

predict = M.Tensor(np.ones([2, 3, 224, 224]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([2]).astype(np.int32))
net = TrainStepWrap(NetWithLossClass(network, sparse=True))

export(net, predict, label, file_name="alexnet_train.pb", file_format='MINDIR')
print("finish export")

saveInOut("../train_io/lenet", x, label, n, net)
print("finish generate test IO")
