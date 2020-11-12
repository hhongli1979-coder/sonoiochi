import sys
import numpy as np
import mindspore as M
import os
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile

model_zoo_path=os.environ['CLOUD_MODEL_ZOO']
sys.path.append(model_zoo_path + 'official/cv/resnet/src')

from resnet import resnet50

########################################################################################################################################################

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = resnet50(class_num=10)
n.conv1 =  M.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=0, pad_mode='same', 
            weight_init=M.Tensor(np.random.randn(64,1,7,7).astype(np.float32)*0.01))

# x=M.Tensor(np.ones((32,1,32,32)), M.float32)
x=M.Tensor(np.random.randn(32,1,32,32), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))

net = TrainStepWrap(NetWithLossClass(n),  optimizer="SGD")
export(net, x, label, file_name="resnet_train.mindir", file_format='MINDIR')

# print("finished exporting")

saveInOut("../train_io/resnet", x, label, n, net)
createCalibOutputFile("../train_io/resnet", x, n, "707", 2, 32, 10, 1, 1)  # output size = batch*num_of_classes
# print("finish generate test IO")