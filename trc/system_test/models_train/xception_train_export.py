import sys
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/xception/')

from src.Xception import Xception

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

batch = 2

n = Xception(num_classes=1000)
n.dropout = nn.Dropout(keep_prob=1.0)

x=M.Tensor(np.random.randn(batch,3,299,299), M.float32)
label = M.Tensor(np.zeros([batch, 1000]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)

net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="xception_train", file_format='MINDIR')
# export(n, x, file_name="xceptionv3_inference", file_format='MINDIR')

saveInOut("../train_io/xception", x, label, n, net, epoch=epoch_num)
