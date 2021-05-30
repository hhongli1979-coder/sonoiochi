import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

sys.path.append('../../../model_zoo/official/cv/resnet/src/')
from resnet import resnet50

########################################################################################################################################################

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = resnet50(class_num=10)
n.conv1 =  M.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=0, pad_mode='same', 
            weight_init=M.Tensor(np.random.randn(64,1,7,7).astype(np.float32)*0.01))

n.set_train()

x=M.Tensor(np.ones((32,1,32,32)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n))
export(net, x, label, file_name="resnet_tod.pb", file_format='MINDIR')

print("finished exporting")
