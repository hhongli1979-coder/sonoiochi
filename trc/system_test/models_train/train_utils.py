import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.common.parameter import ParameterTuple
import mindspore as M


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


class TrainStepWrap(nn.Cell):
    """
    TrainStepWrap definition
    """
    def __init__(self, network, optimizer=None):
        super(TrainStepWrap, self).__init__()
        self.network = network
        self.network.set_train()
        self.weights = ParameterTuple(network.trainable_params())
        if optimizer == None or optimizer == "Adam":
          self.optimizer = nn.Adam(self.weights, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, use_locking=False, use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
          if optimizer == None:
            print("Setting Optimizer to Default (Adam)")
        elif optimizer == "Momentum":
          self.optimizer = nn.Momentum(self.weights, 0.01, 0.9, use_nesterov=False)
        elif optimizer == "SGD":
          self.optimizer = nn.SGD(self.weights, learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)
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

def createCalibOutputFile(name, x, net, output_name, dims, batch, height, width, channel):
  y_name = name + "_outputs.bin"
  y=net(x)
  print(y)
  if (type(y) == tuple):
    j = 0
    for t in y:
      with open(y_name, 'w') as f:
        f.write(str(output_name[j]) + " ")
        f.write(str(dims) + " ")
        f.write(str(batch) + " ")
        f.write(str(height) + " ")
        f.write(str(width) + " ")
        f.write(str(channel) + " " + "\n")
        for x in t.asnumpy().flatten():
          f.write(str(x)+' ')
        j = j+1
  else:  # single output
    # print("y:\n", y)
    with open(y_name, 'w') as f:
      f.write(str(output_name) + " ")
      f.write(str(dims) + " ")
      f.write(str(batch) + " ")
      f.write(str(height) + " ")
      f.write(str(width) + " ")
      f.write(str(channel) + " " + "\n")
      for x in y.asnumpy().flatten():
        f.write(str(x)+' ')



def saveInOut(name, x, l, net, net_train, sparse=False, epoch=1):
  x_name = name + "_input1.bin"  
  if (sparse==True):
    x_name = name + "_input2.bin"
  saveT(M.Tensor(x.asnumpy().transpose(0,2,3,1)), x_name)

  l_name = name + "_input2.bin"
  if (sparse==True):
      l_name = name + "_input1.bin"
  saveT(l, l_name)
  
  net.set_train(False)
  y=net(x)
  # print("Before train, set_train false - y:\n", y)
  if isinstance(y,tuple):
    i = 1
    for t in y:
      with open(name + "_output_no_train" + str(i) + ".bin", 'w') as f:
        for j in t.asnumpy().flatten():
          f.write(str(j)+' ')
      i = i+1
  else:
    y2_name = name + "_output_notrain.bin"
    saveT(y, y2_name)
  
  #train network
  net.set_train(True)
  for i in range(epoch):
    z = net_train(x, l)
    print("z:\n",z)

  #save Y after training
  net.set_train(False)
  y=net(x)
  if isinstance(y,tuple):
    i = 1
    for t in y:
      with open(name + "_output" + str(i) + ".bin", 'w') as f:
        for j in t.asnumpy().flatten():
          f.write(str(j)+' ')
      i = i+1
  else:
    y_name = name + "_output1.bin"
    saveT(y, y_name)
    # print(y)


def saveInOutInference(name, x, net):
  x_name = name + "_input1.bin"  
  saveT(M.Tensor(x.asnumpy().transpose(0,2,3,1)), x_name)
  y=net(x)
  if isinstance(y,tuple):
    i = 1
    for t in y:
      with open(name + "_output" + str(i) + ".bin", 'w') as f:
        for j in t.asnumpy().flatten():
          f.write(str(j)+' ')
      i = i+1
  else:
    y_name = name + "_output1.bin"
    saveT(y, y_name)
    # print(y)

def saveInferenceData(name, x, batch):
  at = M.Tensor(x.asnumpy().transpose(0,2,3,1))
  a = at.asnumpy()
  for i in range(batch):
      t = a[i,:,:,:]
      t.tofile(name + "_inf_input" + str(i) + ".bin")