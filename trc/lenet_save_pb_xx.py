import mindspore as M
import numpy as np
import mindspore.nn as nn
from mindspore.common.initializer import TruncatedNormal
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops import composite as C
from mindspore.train.serialization import export
from mindspore.train import Model
from mindspore.nn.metrics import Accuracy

def weight_variable():
    """Weight variable."""
    return TruncatedNormal(0.02)

class TrainStepWrap(nn.Cell):
    """
    TrainStepWrap definition
    """
    def __init__(self, network):
        super(TrainStepWrap, self).__init__()
        self.network = network
        self.network.set_train()
        self.weights = ParameterTuple(network.trainable_params())
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.9)
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.9, use_nesterov=True)
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.9, weight_decay=0.01, loss_scale=0.01, use_nesterov=True)
        #self.optimizer = nn.SGD(self.weights, learning_rate=0.01, momentum=0.9, dampening=0.00, nesterov=True)
        # self.optimizer = nn.SGD(self.weights, learning_rate=0.01, momentum=0.9, dampening=0.01, weight_decay=0.01, nesterov=False, loss_scale=1.0)
        self.optimizer = nn.Adam(self.weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=True, weight_decay=0.0, loss_scale=1.0)
        self.hyper_map = C.HyperMap()
        self.grad = C.GradOperation(get_by_list=True)

    def construct(self, x, label):
        weights = self.weights
        
        grads = self.grad(self.network, weights)(x, label)
        return self.optimizer(grads)

class NetWithLossClass(nn.Cell):
    """
    NetWithLossClass definition
    """
    def __init__(self, network):
        super(NetWithLossClass, self).__init__(auto_prefix=False)
        # self.loss = nn.SoftmaxCrossEntropyWithLogits(is_grad=False, sparse=True, reduction="mean")
        self.loss = nn.SoftmaxCrossEntropyWithLogits()

        self.network = network

    def construct(self, x, label):
        predict = self.network(x)
        loss = self.loss(predict, label)
        #print(loss.shape)
        return loss
########################################################################################################################################################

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

class LeNet5(nn.Cell):
    """
    Lenet network structure
    """

    # define the operator required
    def __init__(self):
        super(LeNet5, self).__init__()
        self.batch_size = 32
        self.conv1 = conv(1, 6, 5)
        self.conv2 = conv(6, 16, 5)
        self.fc1 = fc_with_initialize(16 * 5 * 5, 120)
        self.fc2 = fc_with_initialize(120, 84)
        self.fc3 = fc_with_initialize(84, 10)
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.reshape = P.Reshape()

    # use the preceding operators to construct networks
    def construct(self, x):
        
        x = self.conv1(x)
        
        x = self.relu(x)
        
        x = self.max_pool2d(x)
        
        x = self.conv2(x)
        
        x = self.relu(x)
        
        x = self.max_pool2d(x)
        
        x = self.reshape(x, (self.batch_size, -1))
        
        x = self.fc1(x)
        
        x = self.relu(x)
        
        x = self.fc2(x)
        
        x = self.relu(x)
        
        x = self.fc3(x)
        
        return x

def saveT(t,file):
    x = t.asnumpy()
    x.tofile(file)


#M.context.set_context(mode=M.context.GRAPH_MODE,device_target="CPU", save_graphs=False)
M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)


network = LeNet5()
# network.set_train(mode=False)
network.set_train()
print("start")
predict = M.Tensor(np.ones([32, 1, 32, 32]).astype(np.float32) * 0.01)
label = M.Tensor(np.zeros([32,10]).astype(np.float32))
#label = M.Tensor(np.zeros([32]).astype(np.int32))
net = TrainStepWrap(NetWithLossClass(network))
y=network(predict)

saveT(y, "y_lenet.bin")
saveT(predict, "x_lenet.bin")
#net(predict, label)
print("end_train")
export(net, predict, label, file_name="lenet_train.pb", file_format='MINDIR')
export(network, predict, file_name="lenet_inference.pb", file_format='MINDIR')
print("finish")

# net_loss = nn.SoftmaxCrossEntropyWithLogits(is_grad=True, sparse=True)
# net_opt = nn.Momentum(network.trainable_params(),0.01, 0.0)
# model = Model(network, net_loss, net_opt, metrics={"Accuracy": Accuracy()})


#export(model._network, predict, label, file_name="lenet_train.pb", file_format='BINARY')
