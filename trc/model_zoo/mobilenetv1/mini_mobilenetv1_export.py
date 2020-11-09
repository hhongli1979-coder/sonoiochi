import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

from mini_mobilenet import MobileNet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = MobileNet()
n.set_train()

predict=M.Tensor(np.ones((32,1,32,32)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n))
export(net, predict, label, file_name="mini_mobilenetv1_tod.mindir", file_format='MINDIR')

print("finished exporting")
