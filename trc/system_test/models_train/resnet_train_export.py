import sys
import numpy as np
import mindspore as M
import os
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/resnet/src')

from resnet import resnet50

########################################################################################################################################################

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)
batch = 16
# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

n = resnet50(class_num=10)
# x=M.Tensor(np.ones((32,1,32,32)), M.float32)
x=M.Tensor(np.random.randn(batch,3,224,224), M.float32)
label = M.Tensor(np.zeros([batch, 10]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="resnet_train", file_format='MINDIR')

# print("finished exporting")

saveInOut("../train_io/resnet", x, label, n, net, epoch=epoch_num)
createCalibOutputFile("../train_io/resnet", x, n, "710", 2, batch, 10, 1, 1)  # output size = batch*num_of_classes
# print("finish generate test IO")
