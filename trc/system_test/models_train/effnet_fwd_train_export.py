import sys
import numpy as np
import mindspore as M
from mindspore.train.serialization import export

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap,saveInOutInference

sys.path.append('../../model_zoo/efficientnet/')
from effnet import effnet

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

# get epoch number
epoch_num = 1
if (len(sys.argv) > 1):
    epoch_num = int(sys.argv[1])

n = effnet(num_classes=10)

# x=M.Tensor(np.ones((32,3,224,224)), M.float32)
x=M.Tensor(np.random.randn(1,3,224,224), M.float32)
label = M.Tensor(np.zeros([1, 10]).astype(np.float32))

loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)
optimizer = M.nn.SGD(n.trainable_params(), learning_rate=0.01, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True, loss_scale=1.0)
#net = TrainWrap(n, loss_fn, optimizer)

export(n, x, file_name="effnet_fwd_train", file_format='MINDIR')

saveInOutInference("../train_io/effnet_fwd", x,  n)