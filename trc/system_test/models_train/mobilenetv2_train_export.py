import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import saveInOut, TrainWrap
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/mobilenetv2/')

# from mobilenetV2 import mobilenet_v2
from src.mobilenetV2 import MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="CPU", save_graphs=False)
batch = 32
# get epoch number
epoch_num = 1
if '-e' in sys.argv:
    i = sys.argv.index('-e')
    epoch_num = int(sys.argv[i+1])
    if (epoch_num < 0):
        print("epoch number must be equal/greater than 0")
        sys.exit(1)  

#n = mobilenet_v2()
backbone_net = MobileNetV2Backbone()
head_net = MobileNetV2Head(input_channel=backbone_net.out_channels, num_classes=10, activation = "Sigmoid")
n = mobilenet_v2(backbone_net, head_net)


x=M.Tensor(np.random.randn(batch,3,224,224), M.float32)

export(n,x,file_name="mobilenetv2_fwd",file_format='MINDIR')


label = M.Tensor(np.zeros([batch,10]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.9, beta2=0.999, eps=1e-8,
                      use_nesterov=False, weight_decay=0.0, loss_scale=1)
#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
# optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=False, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

# if (len(sys.argv) > 2) and (sys.argv[2] == "-o"):
if '-o' in sys.argv:
    net = M.amp.build_train_network(n, optimizer, loss_fn, level="O2", loss_scale_manager=None)
    name = "mobilenetv2_mix_precision"
else:
    net = TrainWrap(n, loss_fn, optimizer)
    name = "mobilenetv2"

export(net, x, label, file_name=name + "_train", file_format='MINDIR')
# export(n, x, file_name= name + "_fwd", file_format='MINDIR')

saveInOut("../train_io/" + name, x, label, n, net, epoch=epoch_num)

