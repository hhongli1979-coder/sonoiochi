import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

sys.path.append('../../../model_zoo/official/cv/mobilenetv2/')
# from mobilenetV2 import mobilenet_v2
from src.mobilenetV2 import MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

ir_setting = [
              # t, c, n, s
              [1, 16, 1, 2],
              [6, 24, 2, 2],
              [6, 32, 1, 2],
              [6, 48, 1, 1],
            ]

backbone_net = MobileNetV2Backbone(inverted_residual_setting=ir_setting)
head_net = MobileNetV2Head(input_channel=backbone_net.out_channels,
                                       num_classes=10)
n = mobilenet_v2(backbone_net, head_net)
n.set_train()

x=M.Tensor(np.ones((32,3,224,224)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n), optimizer="Adam")
export(net, x, label, file_name="mini_mobilenetv2_tod.mindir", file_format='MINDIR')

print("finished exporting")
