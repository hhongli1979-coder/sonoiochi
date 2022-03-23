import sys
import os
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.train.serialization import export
from mindspore.common.initializer import TruncatedNormal
from mindspore.ops import operations as P

sys.path.append('../utils')
from train_utils import saveInOut, TrainWrap

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path)

from official.cv.lenet.src.lenet import LeNet5

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="CPU", save_graphs=False)


def weight_variable():
    """Weight variable."""
    return TruncatedNormal(0.02)



def conv(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """
    conv layer weight initial
    """
    weight = weight_variable()
    return nn.Conv2d(in_channels, out_channels,
                     kernel_size=kernel_size, stride=stride, padding=padding,
                     weight_init=weight, has_bias=False, pad_mode="valid")


def fc_with_initialize(input_channels, out_channels):
    """
    fc layer weight initial
    """
    weight = weight_variable()
    bias = weight_variable()
    return nn.Dense(input_channels, out_channels, weight, bias)

def bn(num_of_features):
    """
    batch norm layer
    """

    return nn.BatchNorm2d(num_of_features)

from mindspore.ops.composite import clip_by_value
def clip(x):
    x = P.Cast()(x, M.float32)
    y = x + 3.0
    y = clip_by_value(y, 0.0, 6.0)
    #y = relu6(y)
    y = y / 6.0
    return x * y

class LeNet5WithBN(nn.Cell):
    """
    Lenet network structure
    """

    # define the operator required
    def __init__(self):
        super(LeNet5WithBN, self).__init__()
        self.batch_size = 2
        self.conv1 = conv(1, 6, 5)
        self.bn1 = bn(6)
        self.clip = clip
        # self.conv2 = conv(6, 16, 5)
        # self.bn2 = bn(16)
        # self.fc1 = fc_with_initialize(16 * 5 * 5, 120)
        # self.fc2 = fc_with_initialize(120, 84)
        # self.fc3 = fc_with_initialize(84, 10)
        self.fc4 = fc_with_initialize( 6 * 28 * 28, 10)
        self.relu = nn.ReLU()
        # self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.reshape = P.Reshape()

    # use the preceding operators to construct networks
    def construct(self, x):        
        x = self.conv1(x)
        y = x + 3
        x = y * x
        x = x + y       
        x = self.clip(x)        
        x = self.bn1(x)
        x = self.reshape(x, (self.batch_size, -1))
        x = self.fc4(x)
        return x

        # x = self.max_pool2d(x)
        # x = self.conv2(x) 
        # x = self.bn2(x)       
        # x = self.relu(x)
        # x = self.max_pool2d(x)
        # x = self.reshape(x, (self.batch_size, -1))
        # x = self.fc1(x)
        # x = self.relu(x)
        # x = self.fc2(x)
        # x = self.relu(x)
        # x = self.fc3(x)
        # return x


#M.context.set_context(mode=M.context.GRAPH_MODE,device_target="CPU", save_graphs=False)
M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="CPU", save_graphs=False)
# get epoch number
epoch_num = 1
if '-e' in sys.argv:
    i = sys.argv.index('-e')
    epoch_num = int(sys.argv[i+1])
    if (epoch_num < 0):
        print("epoch number must be equal/greater than 0")
        sys.exit(1)

n = LeNet5()
#n = LeNet5WithBN()

# x=M.Tensor(np.random.randn(2,1,32,32), M.float32)
# label = M.Tensor(np.zeros([2]).astype(np.int32))
# #"mean", "sum"
# loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
# #optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
# #optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
# optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.5, beta2=0.7, eps=1e-2, use_locking=True, use_nesterov=False, weight_decay=0.0, loss_scale=0.3)
# net = TrainWrap(n, loss_fn, optimizer)

#x=M.Tensor(np.random.randn(32,1,32,32), M.float32)
x=M.Tensor(np.random.normal(1., 1., (32,1,32,32)), M.float32)
#label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
#"mean", "sum"
#loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction='mean')
#loss_fn = P.SigmoidCrossEntropyWithLogits()  # not good
#label = M.Tensor(np.zeros([32]).astype(np.int32))
# loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean') # not good
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
# loss_fn=M.nn.L1Loss(reduction='mean')
# loss_fn=M.nn.L1Loss()
# loss_fn=M.nn.MSELoss(reduction='mean')
#loss_fn=M.nn.MSELoss()

#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
#optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
#optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.5, beta2=0.7, eps=1e-2, use_locking=True, use_nesterov=False, weight_decay=0, loss_scale=0.3)
# optimizer = M.nn.Adam(n.trainable_params(),eps=1e-2, weight_decay=0.5, loss_scale=0.3)

optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.9, beta2=0.999, eps=1e-8,
                      use_nesterov=False, weight_decay=0.0, loss_scale=1)
#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False, weight_decay=0.5, loss_scale=0.3)
net = TrainWrap(n, loss_fn, optimizer)

if '-o' in sys.argv:
    net = M.amp.build_train_network(n, optimizer, loss_fn, level="O2", loss_scale_manager=None)
    name = "lenet_mix_precision"
else:
    net = TrainWrap(n, loss_fn, optimizer)
    name = "lenet"

# export(n,x,file_name= name + "_fwd", file_format='MINDIR')
export(net, x, label, file_name= name + "_train", file_format='MINDIR')

saveInOut("../train_io/" + name, x, label, n, net, sparse=False, epoch=epoch_num)
