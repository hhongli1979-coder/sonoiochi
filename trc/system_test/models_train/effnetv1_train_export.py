import sys
import os
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, saveT, createCalibOutputFile, TrainWrap


model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/efficientnet/src')


from efficientnet import  efficientnet_b0

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

n = efficientnet_b0(num_classes=1000)

x=M.Tensor(np.random.randn(2,3,224,224), M.float32)
label = M.Tensor(np.zeros([2, 1000]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="effnetv1_train.mindir", file_format='MINDIR')

saveInOut("../train_io/effnetv1", x, label, n, net, epoch=epoch_num)
createCalibOutputFile("../train_io/effnetv1", x, n, "1284", 2, 2, 1000, 1, 1)  # output size = batch*num_of_classes
#1137
#wo clip 843
#relu6 instead of clip 1137
#1284 Model zoo (clip) 1284
#877 Emir