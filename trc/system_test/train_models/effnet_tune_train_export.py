import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from effnet import effnet
from effnet_tune import effnet_tune, effnet_tunev2

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, createCalibOutputFile, saveInOut, saveT

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

# generate tune network
backbone_net, tune_net, tune_net_with_grad, network = effnet_tunev2(num_classes=10)
x = M.Tensor(np.random.randn(2,3,224,224), M.float32)
label = M.Tensor(np.zeros([2, 10]).astype(np.float32))
export(network, x, label, file_name="effnet_tune_train.mindir", file_format='MINDIR')

inf_nets =  M.nn.SequentialCell([backbone_net, tune_net])

name = "../train_io/effnet_tune"
x_name = name + "_input1.bin"  
saveT(M.Tensor(x.asnumpy().transpose(0,2,3,1)), x_name)

l_name = name + "_input2.bin"  
saveT(label, l_name)
  
#train network
tune_net_with_grad.set_train(True)
for i in range(epoch_num):
    network(x, label)

#save Y after training
inf_nets.set_train(False)
y=inf_nets(x)
y_name = name + "_output1.bin"
saveT(y, y_name)


createCalibOutputFile("../train_io/effnet_tune", x, inf_nets, "841", 2, 2, 10, 1, 1)  # output size = batch*num_of_classes
