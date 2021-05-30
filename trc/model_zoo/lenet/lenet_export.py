import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

#sys.path.append('../utils')
sys.path.append('../../system_test/train_models')
from train_utils import TrainWrap

sys.path.append('../../../model_zoo/official/cv/lenet/src/')
from lenet import LeNet5

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = LeNet5()

x=M.Tensor(np.ones((32,1,32,32)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction='mean')
#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
#optimizer = M.nn.SGD(n.trainable_params(), learning_rate=1e-3, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
net = TrainWrap(n, loss_fn, optimizer)

export(net, x, label, file_name="lenet_tod.mindir", file_format='MINDIR')

print("finished exporting")
