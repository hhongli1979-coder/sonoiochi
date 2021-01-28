import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/densenet121/')

from src.network.densenet import DenseNet121

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

batch = 2
n = DenseNet121(num_classes=10)

x=M.Tensor(np.random.randn(batch,3,224,224), M.float32)
label = M.Tensor(np.zeros([batch, 10]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.001, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=0.9)

net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="densenet_train", file_format='MINDIR')


saveInOut("../train_io/densenet", x, label, n, net, epoch=epoch_num)
createCalibOutputFile("../train_io/densenet", x, n, "1641", 2, batch, 10, 1, 1)  # output size = batch*num_of_classes
