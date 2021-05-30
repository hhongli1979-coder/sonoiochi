
import numpy as np
import sys
sys.path.append('../system_test/models_train/')
import mindspore as M
from mindspore.train.serialization import export, load_checkpoint, save_checkpoint
from MM import get_emoji_ms_model
from emoji_model import EmojiModel
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore import Tensor
from train_utils import TrainWrap

M.context.set_context(mode=M.context.GRAPH_MODE,device_target="GPU", save_graphs=False)

# add Checkpoint
# net = get_emoji_ms_model(wayc=26, use_bb = True, use_head=True, reset_head=False)
# save_checkpoint(net, "emnist.ckpt")

# net = get_emoji_ms_model(wayc=26, use_bb = True, use_head=False, reset_head=False)
# save_checkpoint(net, "emnist_bb.ckpt")

# net = get_emoji_ms_model(wayc=26, use_bb = False, use_head=True, reset_head=False)
# save_checkpoint(net, "emnist_head.ckpt")

# net = get_emoji_ms_model(wayc=10, use_bb = True, use_head=True, reset_head=True)
# save_checkpoint(net, "emoji.ckpt")

# net = get_emoji_ms_model(wayc=10, use_bb = False, use_head=True, reset_head=True)
# save_checkpoint(net, "emoji_head.ckpt")


BATCH = 1
CLS_NUM = 10

#Export EMNIST_INFER
net = EmojiModel(wayc=26, use_bb=True, use_head=True)
load_checkpoint("emnist.ckpt", net)
x = M.Tensor(np.random.randn(BATCH, 1, 28, 28), M.float32)
export(net, x, file_name="emnist", file_format='MINDIR')

#Export EMNIST_BB
net = EmojiModel(wayc=26, use_bb=True, use_head=False)
load_checkpoint("emnist_bb.ckpt", net)
x = M.Tensor(np.random.randn(BATCH, 1, 28, 28), M.float32)
export(net, x, file_name="emnist_bb", file_format='MINDIR')

#Export EMNIST_HEAD
net = EmojiModel(wayc=26, use_bb=False, use_head=True)
load_checkpoint("emnist_head.ckpt", net)
x = M.Tensor(np.random.randn(BATCH, 256, 3, 3), M.float32)
export(net, x, file_name="emnist_head", file_format='MINDIR')

#Export Emoji train
net = EmojiModel(wayc=10, use_bb=True, use_head=True)
load_checkpoint("emoji.ckpt", net)
x = M.Tensor(np.random.randn(BATCH, 1, 28, 28), M.float32)
#label = M.Tensor(np.zeros([BATCH, CLS_NUM]).astype(np.float32))
label = M.Tensor(np.zeros(BATCH).astype(np.int32))
parameters = ParameterTuple(net.c5.trainable_params())
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=True)#, reduction='mean')
optimizer = M.nn.SGD(parameters, learning_rate=0.01, momentum=0.9, weight_decay=1e-2)
net_with_Train = TrainWrap(net, loss_fn, optimizer, parameters)
export(net_with_Train, x, label, file_name="emoji_train", file_format='MINDIR')

#Export Emoji head
net = EmojiModel(wayc=10, use_bb=False, use_head=True)
load_checkpoint("emoji_head.ckpt", net)
x = M.Tensor(np.random.randn(BATCH, 256, 3, 3), M.float32)
#label = M.Tensor(np.zeros([BATCH, CLS_NUM]).astype(np.float32))
label = M.Tensor(np.zeros(BATCH).astype(np.int32))
loss_fn = M.nn.SoftmaxCrossEntropyWithLogits(sparse=True)#, reduction='mean')
optimizer = M.nn.SGD(net.trainable_params(), learning_rate=0.01, momentum=0.9, weight_decay=1e-2)
net_with_Train = TrainWrap(net, loss_fn, optimizer)
export(net_with_Train, x, label, file_name="emoji_head", file_format='MINDIR')
