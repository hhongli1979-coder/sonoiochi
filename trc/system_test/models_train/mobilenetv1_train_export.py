import os
import sys
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.train.serialization import export, save_checkpoint, load_checkpoint
from train_utils import saveInOut, TrainWrap
from mindspore import Tensor


batch = 8
class GlobalAvgPooling(nn.Cell):
    """
    Global avg pooling definition.

    Args:

    Returns:
        Tensor, output tensor.

    Examples:
        >>> GlobalAvgPooling()
    """

    def __init__(self):
        super(GlobalAvgPooling, self).__init__()
        self.mean = P.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.mean(x, (2, 3))
        return x


class ConvBNReLU(nn.Cell):
    def __init__(self, inp, oup, stride):
        super(ConvBNReLU, self).__init__()
        conv2d = nn.Conv2d(in_channels=inp, out_channels=oup, kernel_size=3, stride=stride, pad_mode='pad', padding=1, has_bias=False)
        bn =  nn.BatchNorm2d(num_features=oup)
        act =   nn.LeakyReLU()
        act =   nn.ReLU6()   
        layers = [conv2d, bn, act]
        self.features = nn.SequentialCell(layers)

    def construct(self, x):
        output = self.features(x)
        return output


class DwBNReLU(nn.Cell):
    def __init__(self, inp, oup, stride):
        super(DwBNReLU, self).__init__()
        conv = nn.Conv2d(in_channels=inp, out_channels=inp, kernel_size=3, stride=stride, pad_mode='pad', padding=1, group=inp, has_bias=False)
        bn =  nn.BatchNorm2d(num_features=inp)
        act =   nn.LeakyReLU()
        act =   nn.ReLU6()          
        conv2 = nn.Conv2d(in_channels=inp, out_channels=oup, kernel_size=1, stride=1, pad_mode='pad', padding=0, has_bias=False)
        bn2   =     nn.BatchNorm2d(num_features=oup)
        act2 =        nn.LeakyReLU()
        act2 =   nn.ReLU6()        
        layers = [conv, bn, act, conv2, bn2, act2]
        self.features = nn.SequentialCell(layers)

    def construct(self, x):
        output = self.features(x)
        return output

class TRC_MobileNetV1(nn.Cell):
    def __init__(self):
        super(TRC_MobileNetV1, self).__init__()

        self.model = nn.SequentialCell(
            ConvBNReLU(  3,  32, 2), 
            DwBNReLU( 32,  64, 1),
            DwBNReLU( 64, 128, 2),
            DwBNReLU(128, 128, 1),
            DwBNReLU(128, 256, 2),
            DwBNReLU(256, 256, 1),
            DwBNReLU(256, 512, 2),
            DwBNReLU(512, 512, 1),
            DwBNReLU(512, 512, 1),
            DwBNReLU(512, 512, 1),
            DwBNReLU(512, 512, 1),
            DwBNReLU(512, 512, 1),
            DwBNReLU(512, 1024, 2),
            DwBNReLU(1024, 1024, 1),
            #GlobalAvgPooling() 
        )
        self.ave = nn.AvgPool2d(kernel_size=7)
        self.fc = nn.Dense(1024, 10)
        #self.fc = nn.DenseBnAct(1024, 10, has_bias=True, has_bn=True)
        
        self._initialize_weights()


    def _initialize_weights(self):
        self.init_parameters_data()          
        for _, m in self.cells_and_names():
            if isinstance(m, (nn.Conv2d)):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.set_data(Tensor(np.random.normal(0, np.sqrt(2. / n),
                                                          m.weight.data.shape).astype("float32")))
                if m.bias is not None:
                    m.bias.set_data(
                        Tensor(np.zeros(m.bias.data.shape, dtype="float32")))
            elif isinstance(m, nn.BatchNorm2d):
                m.gamma.set_data(
                    Tensor(np.ones(m.gamma.data.shape, dtype="float32")))
                m.beta.set_data(
                    Tensor(np.zeros(m.beta.data.shape, dtype="float32")))
            elif isinstance(m, nn.Dense):
                m.weight.set_data(Tensor(np.random.normal(
                    0, 0.01, m.weight.data.shape).astype("float32")))
                if m.bias is not None:
                    m.bias.set_data(
                        Tensor(np.zeros(m.bias.data.shape, dtype="float32")))

    def construct(self, x):
        x = self.model(x)
        x=self.ave(x)
        x = P.Reshape()(x, (-1, 1024))
        x = self.fc(x)
        return x

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/mobilenetv1/')
from src.mobilenet_v1 import MobileNetV1


M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)
#M.context.set_context(mode=M.context.GRAPH_MODE,device_target="CPU", save_graphs=False)
#n = TRC_MobileNetV1()
n = MobileNetV1(10)


x=M.Tensor(np.random.randn(batch,3,224,224), M.float32)
label = M.Tensor(np.zeros([batch, 10]).astype(np.float32))
#x=M.Tensor(np.random.normal(0., 1., (2,3,224,224)), M.float32)
#label=M.Tensor(np.random.normal(0., 1., (2, 10)), M.float32)

# get epoch number
epoch_num = 1
if '-e' in sys.argv:
    i = sys.argv.index('-e')
    epoch_num = int(sys.argv[i+1])
    if (epoch_num < 0):
        print("epoch number must be equal/greater than 0")
        sys.exit(1) 

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
#optimizer = M.nn.Momentum(n.trainable_params(), 0.01, 0.9, use_nesterov=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=1e-2, momentum=0.9, dampening=0.1, weight_decay=0.0, nesterov=False, loss_scale=1.0)
#optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=0.4)
#optimizer = M.nn.Adam(n.trainable_params(), learning_rate=1e-2, beta1=0.5, beta2=0.7, eps=1e-2, use_locking=True, use_nesterov=False, weight_decay=0.0, loss_scale=0.3)
if '-o' in sys.argv:
    net = M.amp.build_train_network(n, optimizer, loss_fn, level="O2", loss_scale_manager=None)
    name = "mobilenetv1_mix_precision"
else:
    net = TrainWrap(n, loss_fn, optimizer)
    name = "mobilenetv1"


export(net, x, label, file_name=name + "_train", file_format='MINDIR')
# save_checkpoint(net, "MBv1.ckpt")
# load_checkpoint("MBv1.ckpt", net)


def myPrint(name, grad_input, grad_output):
    for i, grad in enumerate(grad_input):
        print("layer {} in{} shape {} val{}".format(name, i, grad.shape, grad.asnumpy()[..., 0]))
    for i, grad in enumerate(grad_output):
        print("layer {} out{} shape {} val{}".format(name, i, grad.shape, grad.asnumpy()[..., 0]))


for _, cell in net.network._backbone.cells_and_names():
    if isinstance(cell, nn.AvgPool2d):
        cell.register_backward_hook(myPrint)

saveInOut("../train_io/" + name, x, label, n, net, epoch=epoch_num)
#LEAKY 410



#relu 357(avg) \\ 356(GAP) \\

