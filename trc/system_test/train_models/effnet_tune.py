"""EffNet Tune layer model define"""
import sys
import numpy as np
import mindspore.nn as nn
from effnet import effnet
from mindspore.train.serialization import load_checkpoint
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops import composite as C
from mindspore.ops import operations as P

class NetTuneLayer(nn.Cell):
    """
    NetTuneLayer definition
    """
    def __init__(self, network, num_classes=10):
        super(NetTuneLayer, self).__init__()
        self.network = network
        self.classifier = nn.Dense(1000, num_classes)
        self.relu = nn.ReLU()
        self.tune_weights = ParameterTuple(self.classifier.trainable_params())

    def construct(self, x):
        x = self.network(x)
        # x = P.Reshape()(x,(-1, 1000))
        x = self.relu(x)
        x = self.classifier(x)
        return x



class TrainStepWrap(nn.Cell):
    """
    TrainStepWrap definition
    """
    def __init__(self, network, weights):
        super(TrainStepWrap, self).__init__()
        self.network = network
        self.network.set_train()
        self.weights = weights
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.0)
        self.optimizer = nn.Adam(self.weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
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
        self.loss = nn.SoftmaxCrossEntropyWithLogits()
        self.network = network

    def construct(self, x, label):
        x = self.network(x)
        return self.loss(x, label)


def TrainWrap(net, loss_fn=None, optimizer=None, weights=None):
  if loss_fn == None:
    loss_fn = nn.SoftmaxCrossEntropyWithLogits()
  loss_net = nn.WithLossCell(net, loss_fn)
  loss_net.set_train()
  if weights == None:
    weights = ParameterTuple(net.trainable_params())
  if optimizer == None:
     optimizer = nn.Adam(weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
  train_net = nn.TrainOneStepCell(loss_net, optimizer)

  return train_net

def effnet_tune(**kwargs):
   
    #step I - Generate effnetB0 and load pre trained weights
    backbone_net = effnet(num_classes=1000)
    load_checkpoint("effNet_logits.ckpt", net=backbone_net)
    
    #step II - Add Tune Layer on top of backbone
    tune_net = NetTuneLayer(backbone_net, **kwargs)

    #step III - bind tune parameters
    network = TrainStepWrap(NetWithLossClass(tune_net), tune_net.tune_weights)
   
    return network















    ############################################################


class NetTuneLayerv2(nn.Cell):
    """
    NetTuneLayerv2 definition
    """
    def __init__(self, num_classes=10):
        super(NetTuneLayerv2, self).__init__()
        self.classifier_tune = nn.Dense(1000, num_classes)
        self.relu = nn.ReLU()

    def construct(self, x):
        # x = P.Reshape()(x,(-1, 1000))
        x = self.relu(x)
        x = self.classifier_tune(x)
        return x



class TrainStepWrapv2(nn.Cell):
    """
    TrainStepWrapv2 definition
    """
    def __init__(self, network):
        super(TrainStepWrapv2, self).__init__()
        self.network = network
        self.network.set_train()
        self.weights = ParameterTuple(network.trainable_params())
        #self.optimizer = nn.Momentum(self.weights, 0.01, 0.0)
        self.optimizer = nn.Adam(self.weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
        self.hyper_map = C.HyperMap()
        self.grad = C.GradOperation(get_by_list=True)

    def construct(self, x, label):
        weights = self.weights
        grads = self.grad(self.network, weights)(x, label)
        return self.optimizer(grads)


class TuneCombine(nn.Cell):
    """
    TuneCombine architecture.

    Args:
        backbone (Cell): the features extract layers.
        head (Cell):  the tune learned graph.
    Returns:
        Tensor, output tensor.

    Examples:
        >>> TuneCombine(num_classes=1000)
    """

    def __init__(self, backbone, tune):
        super(TuneCombine, self).__init__(auto_prefix=False)
        self.backbone = backbone
        self.tune = tune

    def construct(self, x, l):
        x = self.backbone(x)
        x = self.tune(x, l)
        return x


def effnet_tunev2(**kwargs):
   
    #step I - Generate effnetB0 and load pre trained weights
    backbone_net = effnet(num_classes=1000)
    load_checkpoint("effNet_logits.ckpt", net=backbone_net)
    
    #step II - Add Tune Layer on top of backbone
    tune_net = NetTuneLayerv2(**kwargs)

    #step III - add grad operations
    optimizer = nn.Adam(tune_net.trainable_params(), learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
    loss = nn.SoftmaxCrossEntropyWithLogits()

    tune_net_with_grad = TrainWrap(tune_net, loss, optimizer)
    #tune_net_with_grad = TrainStepWrapv2(NetWithLossClass(tune_net))

    #step IV - concatinate tune to backbone
    network = TuneCombine(backbone_net, tune_net_with_grad)
    return backbone_net, tune_net, tune_net_with_grad, network 