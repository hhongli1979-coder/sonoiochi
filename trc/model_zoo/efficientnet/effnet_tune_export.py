
import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from effnet_tune import effnet_tune
from effnet_tune import effnet_tunev2

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

# generate tune network
net = effnet_tunev2(num_classes=10)
x = M.Tensor(np.ones((32,3,224,224)), M.float32)

label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
export(net, x, label, file_name="effnet_tune_tod.pb", file_format='MINDIR')