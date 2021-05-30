import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass

sys.path.append('../../../model_zoo/official/cv/mobilenetv3/')
from src.mobilenetV3 import mobilenet_v3_small

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

n = mobilenet_v3_small(num_classes=10)
n.set_train()

x=M.Tensor(np.ones((32,3,224,224)), M.float32)
label = M.Tensor(np.zeros([32, 10]).astype(np.float32))
net = TrainStepWrap(NetWithLossClass(n), optimizer="Adam")
export(net, x, label, file_name="mobilenetv3_tod.mindir", file_format='MINDIR')

print("finished exporting")
