import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/mobilenetv2/')

# from mobilenetV2 import mobilenet_v2
from src.mobilenetV2 import MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

#n = mobilenet_v2()
backbone_net = MobileNetV2Backbone()
head_net = MobileNetV2Head(input_channel=backbone_net.out_channels, num_classes=10)
n = mobilenet_v2(backbone_net, head_net)

# x=M.Tensor(np.ones((2,3,224,224)), M.float32)
x=M.Tensor(np.random.randn(2,3,224,224), M.float32)
# label = M.Tensor(np.zeros([2]).astype(np.int32))
# net = TrainStepWrap(NetWithLossClass(n, sparse=True), optimizer="Adam")
label = M.Tensor(np.zeros([2,10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n), optimizer="SGD")


export(net, x, label, file_name="mobilenetv2_train.mindir", file_format='MINDIR')
print("finished exporting")

saveInOut("../train_io/mobilenetv2", x, label, n, net)
createCalibOutputFile("../train_io/mobilenetv2", x, n, "674", 2, 2, 10, 1, 1)  # output size = batch*num_of_classes
print("finish generate test IO")