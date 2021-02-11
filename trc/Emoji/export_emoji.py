
import numpy as np
import sys
sys.path.append('../system_test/models_train/')
import mindspore as M
from mindspore.train.serialization import export, load_checkpoint, save_checkpoint
#from MM import get_emoji_ms_model, EmojiModel
from emoji_model import EmojiModel
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore import Tensor
from train_utils import TrainWrap

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

# add Checkpoint
# net = get_emoji_ms_model()
# save_checkpoint(net, "Emoji.ckpt")

net = EmojiModel()
load_checkpoint("Emoji.ckpt", net)


BATCH = 1
CLS_NUM = 10

x = M.Tensor(np.random.randn(BATCH, 1, 28, 28), M.float32)
label = M.Tensor(np.zeros([BATCH, CLS_NUM]).astype(np.float32))

parameters = ParameterTuple(net.c5.trainable_params())
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=False)#, reduction='mean')
optimizer = M.nn.SGD(parameters, learning_rate=0.01, momentum=0.9, weight_decay=1e-3)

net_with_Train = TrainWrap(net, loss_fn, optimizer, parameters)
export(net_with_Train, x, label, file_name="emoji_train", file_format='MINDIR')
