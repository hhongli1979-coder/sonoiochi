import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.common.parameter import ParameterTuple

class TrainStepWrap(nn.Cell):
    """
    TrainStepWrap definition
    """
    def __init__(self, network, optimizer=None, weights=None):
        super(TrainStepWrap, self).__init__()
        self.network = network
        self.network.set_train()
        if weights != None:
          self.weights=weights
        else:
          self.weights = ParameterTuple(network.trainable_params())
        if optimizer == None or optimizer == "Adam":
          self.optimizer = nn.Adam(self.weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=True, weight_decay=0.0, loss_scale=1.0)
          if optimizer == None:
            print("Setting Optimizer to Default (Adam)")
        elif optimizer == "Momentum":
          self.optimizer = nn.Momentum(self.weights, 1e-3, 0.9, use_nesterov=True)
        elif optimizer == "SGD":
          self.optimizer = nn.SGD(self.weights, learning_rate=1e-3, momentum=0.9, dampening=0.01, weight_decay=0.01, nesterov=False, loss_scale=1.0)
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.9)
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.9, use_nesterov=True)
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.9, weight_decay=0.01, loss_scale=0.01, use_nesterov=True)
        #self.optimizer = nn.SGD(self.weights, learning_rate=0.01, momentum=0.9, dampening=0.00, nesterov=True)
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.0)
        #self.optimizer = nn.Adam(self.weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=True, weight_decay=0.0, loss_scale=1.0)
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
    def __init__(self, network, sparse=False, reduction='none'):
        super(NetWithLossClass, self).__init__(auto_prefix=False)
        self.loss = nn.SoftmaxCrossEntropyWithLogits(sparse=sparse, reduction=reduction)
        self.network = network

    def construct(self, x, label):
        y = self.network(x)
        return self.loss(y, label)


def saveT(t,file):
    x = t.asnumpy()
    x.tofile(file)
