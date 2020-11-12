import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

sys.path.append('../../../model_zoo/official/cv/lenet/src/')
from lenet import LeNet5

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = LeNet5()
n.set_train()

x=M.Tensor(np.ones((32,1,32,32)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
<<<<<<< HEAD
net = TrainStepWrap(NetWithLossClass(n), optimizer="Momentum")
=======
net = TrainStepWrap(NetWithLossClass(n), optimizer="SGD")
>>>>>>> 216c8f1252ea7c00fbc8f0a365e24df773206333
export(net, x, label, file_name="lenet_tod.mindir", file_format='MINDIR')

print("finished exporting")
