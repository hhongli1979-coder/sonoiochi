import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/mobilenetv2/')

# from mobilenetV2 import mobilenet_v2
from src.mobilenetV2 import MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)
batch = 16
# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

#n = mobilenet_v2()
backbone_net = MobileNetV2Backbone()
head_net = MobileNetV2Head(input_channel=backbone_net.out_channels, num_classes=10)
n = mobilenet_v2(backbone_net, head_net)


x=M.Tensor(np.random.randn(batch,3,224,224), M.float32)
label = M.Tensor(np.zeros([batch,10]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
#optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=False, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="mobilenetv2_train", file_format='MINDIR')

saveInOut("../train_io/mobilenetv2", x, label, n, net, epoch=epoch_num)
createCalibOutputFile("../train_io/mobilenetv2", x, n, "675", 2, batch, 10, 1, 1)  # output size = batch*num_of_classes
