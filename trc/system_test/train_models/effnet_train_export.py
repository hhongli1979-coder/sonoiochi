import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile

sys.path.append('../../model_zoo/efficientnet/')
from effnet import effnet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = effnet(num_classes=10)

# x=M.Tensor(np.ones((32,3,224,224)), M.float32)
x=M.Tensor(np.random.randn(2,3,224,224), M.float32)
label = M.Tensor(np.zeros([2, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n), optimizer="SGD")
export(net, x, label, file_name="effnet_train.mindir", file_format='MINDIR')

print("finish export")

saveInOut("../train_io/effnet", x, label, n, net)
createCalibOutputFile("../train_io/effnet", x, n, "877", 2, 2, 10, 1, 1)  # output size = batch*num_of_classes
print("finish generate test IO")