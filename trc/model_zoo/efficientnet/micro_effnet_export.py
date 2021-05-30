import sys
import numpy as np
import mindspore as M
from micro_effnet import micro_effnet
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

# micro effnet is designed for MNIST data
n = micro_effnet(num_classes=10)
n.set_train()

x=M.Tensor(np.ones((32,1,32,32)), M.float32) 
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n))
export(net, x, label, file_name="micro_effnet_tod.pb", file_format='MINDIR')

print("finished exporting")



