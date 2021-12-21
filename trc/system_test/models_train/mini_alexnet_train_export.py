import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import saveInOut, TrainWrap

from mini_alexnet import AlexNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

batch = 8
# get epoch number
epoch_num = 1
if '-e' in sys.argv:
    i = sys.argv.index('-e')
    epoch_num = int(sys.argv[i+1])
    if (epoch_num < 0):
        print("epoch number must be equal/greater than 0")
        sys.exit(1) 


# Mini alexnet is designed for MNIST data
number_of_classes = 10
network = AlexNet(phase='test')

x = M.Tensor(np.ones([batch, 1, 32, 32]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([batch,number_of_classes]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.Adam(network.trainable_params(), learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)

if '-o' in sys.argv:
    net = M.amp.build_train_network(network, optimizer, loss_fn, level="O2", loss_scale_manager=None)
    name = "mini_alexnet_mix_precision"
else:
    net = TrainWrap(network, loss_fn, optimizer)
    name = "mini_alexnet"
export(net, x, label, file_name= name + "_train", file_format='MINDIR')

saveInOut("../train_io/" + name, x, label, network, net, epoch=epoch_num)

