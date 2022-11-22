"""quant_mobilenetv2"""
import random
import numpy as np

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor

from ....models.official.cv.mobilenetv2.src.mobilenetV2 import MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2
from mindspore_gs import SimulatedQuantizationAwareTraining as SimQAT

def define_net():
    backbone_net = MobileNetV2Backbone()
    activation = "None"
    head_net = MobileNetV2Head(input_channel=backbone_net.out_channels,
                               num_classes=2,
                               activation=activation)
    net = mobilenet_v2(backbone_net, head_net)
    return backbone_net, head_net, net

def test_mobilenet():
    backbone_net, head_net, net = define_net()
    algo = SimQAT()
    quanted_network = algo.apply(net)
    predict = Tensor(np.ones([1, 3, 224, 224]).astype(np.float32))
    label = Tensor(np.zeros([1, 10]).astype(np.float32))
    expect = net(predict)
    output = quanted_network(predict)
    assert np.allclose(output.asnumpy(),expect.asnumpy())
    print(expect.asnumpy(),output.asnumpy())
