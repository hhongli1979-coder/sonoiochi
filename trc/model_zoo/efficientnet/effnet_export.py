import sys
import numpy as np
import mindspore as M
from effnet import effnet
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

n = effnet(num_classes=10)
n.set_train()

x=M.Tensor(np.ones((32,3,224,224)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n))
export(net, x, label, file_name="effnet_tod.pb", file_format='MINDIR')

print("finish")



