import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/mobilenetv3/')

from src.mobilenetV3 import mobilenet_v3_small

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)
batch = 16
# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

n = mobilenet_v3_small(num_classes=10)
x = M.Tensor(np.random.randn(batch,3,224,224), M.float32)
label = M.Tensor(np.zeros([batch, 10]).astype(np.float32))
#"mean", "sum"
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction='mean')
#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.1, nesterov=True, loss_scale=0.4)

#optimizer = M.nn.Momentum(n.trainable_params(), 1e-2, 0.7, use_nesterov=False, weight_decay=0.0, loss_scale=0.3)
#optimizer = M.nn.SGD(n.trainable_params(), learning_rate=1e-1, momentum=0.75, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=0.4)
#optimizer = M.nn.SGD(n.trainable_params(), learning_rate=1e-1, momentum=0.75, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=0.4)
optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.5, beta2=0.7, eps=1e-2, use_locking=True, use_nesterov=False, weight_decay=0.1, loss_scale=0.3)

net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="mobilenetv3_train", file_format='MINDIR')

saveInOut("../train_io/mobilenetv3", x, label, n, net, epoch=epoch_num)
createCalibOutputFile("../train_io/mobilenetv3", x, n, "572", 2, batch, 10, 1, 1)  # output size = batch*num_of_classes

#554
#562
