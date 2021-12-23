import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from train_utils import saveInOut, TrainWrap
import os

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/shufflenetv2/')

from src.shufflenetv2 import ShuffleNetV2

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if '-e' in sys.argv:
    i = sys.argv.index('-e')
    epoch_num = int(sys.argv[i+1])
    if (epoch_num < 0):
        print("epoch number must be equal/greater than 0")
        sys.exit(1)  

batch = 2

n = ShuffleNetV2(n_class=10)

x=M.Tensor(np.random.randn(batch,3,224,224), M.float32)
label = M.Tensor(np.zeros([batch, 10]).astype(np.float32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
# optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
# optimizer = M.nn.Momentum(n.trainable_params(), 0.0, 0.9, use_nesterov=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)

if '-o' in sys.argv:
    net = M.amp.build_train_network(n, optimizer, loss_fn, level="O2", loss_scale_manager=None)
    name = "shufflenetv2_mix_precision"
else:
    net = TrainWrap(n, loss_fn, optimizer)
    name = "shufflenetv2"

export(net, x, label, file_name= name + "_train", file_format='MINDIR')
# export(n, x, file_name= name + "_inference", file_format='MINDIR')


saveInOut("../train_io/" + name, x, label, n, net, epoch=epoch_num)