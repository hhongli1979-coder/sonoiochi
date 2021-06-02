import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.train.serialization import export
from mindspore.common.initializer import initializer

class SingleLayer(nn.Cell):
    def __init__(self, layer, channels):
        super().__init__()
        bias_init = Tensor(np.random.randn(channels), mstype.float32)
        self.bias = Parameter(initializer(bias_init, channels), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = layer
        self.flatten = P.Flatten()

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        x = self.layer(x)
        x = self.flatten(x)
        return x

class SingleFlatLayer(nn.Cell):
    def __init__(self, layer, channels):
        super().__init__()
        bias_init = Tensor(np.random.randn(channels), mstype.float32)
        self.bias = Parameter(initializer(bias_init, channels), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = layer

    def construct(self, x):
        x = self.bias_add(x, self.bias)
        x = self.layer(x)
        return x

class SingleLayerTwoInputs(nn.Cell):
    def __init__(self, layer, channels):
        super().__init__()
        bias_init = Tensor(np.random.randn(channels), mstype.float32)
        self.bias = Parameter(initializer(bias_init, channels), name="bias")
        self.bias_add = P.BiasAdd()
        self.layer = layer
        self.flatten = P.Flatten()

    def construct(self, x):
        y = self.bias_add(x, self.bias)
        x = self.layer(x, y)
        x = self.flatten(x)
        return x
class wrapFp16Layer(nn.Cell):
    def __init__(self, layer):
        super().__init__()
        self.cast = P.Cast() 
        self.layer = layer

    def construct(self, x):
        x = self.layer(x)
        x = self.cast(x, mstype.float32)
        return x

def TrainWrap(net, loss_fn=None, optimizer=None, weights=None):
  if loss_fn == None:
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=False, reduction="mean")
  loss_net = nn.WithLossCell(net, loss_fn)
  loss_net.set_train()
  if weights == None:
    weights = ParameterTuple(net.trainable_params())
  if optimizer == None:
     optimizer = nn.Adam(weights, learning_rate=1e-2, beta1=0.9, beta2=0.999, eps=1e-4, use_locking=False, 
                         use_nesterov=False, weight_decay=0.0, loss_scale=1.0)
  train_net = nn.TrainOneStepCell(loss_net, optimizer)
  return train_net




def SaveT(t,file):
    x = t.asnumpy()
    x.tofile(file)

def SaveInOut(name, x, l, net, net_train, sparse=False, epoch=1):
  x_name = name + "_input1.bin"  
  if (sparse==True):
    x_name = name + "_input2.bin"
  if len(x.shape) == 4:  
    SaveT(Tensor(x.asnumpy().transpose(0,2,3,1)), x_name)
  else:
    SaveT(Tensor(x.asnumpy()), x_name)

  l_name = name + "_input2.bin"
  if (sparse==True):
      l_name = name + "_input1.bin"
  SaveT(l, l_name)
  
  net.set_train(False)
  y=net(x)
  if isinstance(y,tuple):
    i = 3
    for t in y:
      with open(name + "_output" + str(i) + ".bin", 'w') as f:
        for j in t.asnumpy().flatten():
          f.write(str(j)+' ')
      i = i+1
  else:
    y2_name = name + "_output2.bin"
    SaveT(y, y2_name)
  
  #train network
  net.set_train(True)
  for i in range(epoch):
    z = net_train(x, l)
    #print("z: ",z)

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
    SaveT(y, y_name)

def myGradPrint(name, grad_input, grad_output):
    print(name + ":")
    for i, grad in enumerate(grad_input):
        print("\tlayer {} in{} shape {} sum {}".format(name, i, grad.shape, grad.asnumpy().sum()))
    for i, grad in enumerate(grad_output):
        print("\tlayer {} out{} shape {} sum {}".format(name, i, grad.shape, grad.asnumpy().sum()))

def setupGradPrint(net):
  for _, cell in net.network._backbone.cells_and_names(): 
    cell.register_backward_hook(myGradPrint)

def WrapAndExport(n, loss_fn, optimizer, x, name, epoch_num, echo_grad=False):
  output = n(x)
  label = Tensor(np.random.normal(0., 1., output.shape), mstype.float32)
  net = TrainWrap(n, loss_fn, optimizer)
  print("exporting " + name)
  export(net, x, label, file_name = "../mindir/" + name + "_train", file_format='MINDIR')
  if echo_grad:
    setupGradPrint(net)
  SaveInOut("../train_io/" + name , x, label, n, net, epoch=epoch_num)
