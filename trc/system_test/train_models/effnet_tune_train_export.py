import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export
from effnet import effnet
from effnet_tune import effnet_tune

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, createCalibOutputFile, saveInOut

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

# generate tune network
n_train = effnet_tune(num_classes=10)
n_inf = n_train.network.network
x = M.Tensor(np.random.randn(2,3,224,224), M.float32)
label = M.Tensor(np.zeros([2, 10]).astype(np.float32))

export(n_train, x, label, file_name="effnet_tune_train.mindir", file_format='MINDIR')

saveInOut("../train_io/effnet_tune", x, label, n_inf, n_train)
createCalibOutputFile("../train_io/effnet_tune", x, n_inf, "890", 2, 2, 10, 1, 1)  # output size = batch*num_of_classes
