import os
import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/alexnet/src/')
from alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)


# Count the arguments
epoch_num = 1

# get epoch number
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])
    
# Alexnet is designed for ZQ data
number_of_classes = 10
network = AlexNet(phase='test')

x = M.Tensor(np.random.randn(2, 3, 224, 224).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([2,10]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=True)
optimizer = M.nn.SGD(self.weights, learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)
net = TrainWrap(network, loss_fn, optimizer)

export(net, x, label, file_name="alexnet_train.mindir", file_format='MINDIR')

saveInOut("../train_io/alexnet", x, label, network, net, epoch=epoch_num)
createCalibOutputFile("../train_io/alexnet", x, network, "47", 2, 2, number_of_classes, 1, 1)  # output size = batch*num_of_classes

