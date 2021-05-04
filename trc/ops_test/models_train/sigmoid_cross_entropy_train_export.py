import numpy as np
from mindspore import context, nn, Tensor
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.train.serialization import export
from ops_utils import WrapAndExport, SingleFlatLayer

BATCH, CHANNELS = 2, 32

class NetSigmoidCrossEntropyWithLogits(nn.Cell):
    def __init__(self):
        super(NetSigmoidCrossEntropyWithLogits, self).__init__()
        self.loss = P.SigmoidCrossEntropyWithLogits()
        self.labels = Tensor(np.random.randn(BATCH, CHANNELS), mstype.float32)

    def construct(self, logits):
        return self.loss(logits, self.labels)

class Net(nn.Cell):
    def __init__(self, input_channel, out_channel):
        super(Net, self).__init__()
        self.dense = nn.Dense(input_channel, out_channel)
        self.relu = P.ReLU()

    def construct(self, x):
        x = self.dense(x)
        x = self.relu(x)
        return x

# Initialize network and set mixing precision
# net = Net(512, 128)
# net.to_float(mstype.float16)
# # net.dense.to_float(mstype.float32)

# # Define training data, label
# predict = Tensor(np.ones([64, 512]).astype(np.float32) * 0.01)
# label = Tensor(np.zeros([64, 128]).astype(np.float32))

# # Define Loss and Optimizer
# loss = nn.SoftmaxCrossEntropyWithLogits()
# optimizer = Momentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
# net_with_loss = WithLossCell(net, loss)
# train_network = TrainOneStepCell(net_with_loss, optimizer)
# train_network.set_train()

def export(epoch_num=1):
  context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU", save_graphs=False)
  # net = NetSigmoidCrossEntropyWithLogits()
  # n = SingleFlatLayer(net, CHANNELS)
  # n = SingleFlatLayer(P.Neg(), CHANNELS)
  n = Net(512,128)
  n.to_float(mstype.float16)

  predict = Tensor(np.ones([64, 512]).astype(np.float32) * 0.01)
  # label = Tensor(np.zeros([64, 128]).astype(np.float32))
  # logits = Tensor(np.random.randn(BATCH, CHANNELS), mstype.float32)
  optimizer = nn.Momentum(n.trainable_params(), learning_rate=1e-2, momentum=0.9)
  loss = P.SigmoidCrossEntropyWithLogits()
  WrapAndExport(n, loss, optimizer, predict, "sigmoid_cross_entropy", epoch_num)

if __name__ == "__main__":
  export()
