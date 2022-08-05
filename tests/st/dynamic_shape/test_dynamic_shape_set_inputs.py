import mindspore as ms
from mindspore import nn, ops, Tensor, Model
from mindspore import dataset as ds
import numpy as np


def get_data(num, w=2.0, b=3.0):
    for _ in range(num):
        x = np.random.uniform(-10.0, 10.0)
        noise = np.random.normal(0, 1)
        y = x * w + b + noise
        yield np.array([x]).astype(np.float32), np.array([y]).astype(np.float32)


def create_dataset(num_data, batch_size=16):
    dataset = ds.GeneratorDataset(list(get_data(num_data)), column_names=['data', 'label'])
    dataset = dataset.batch(batch_size)
    return dataset


class NetAddN(nn.Cell):
    def __init__(self):
        super(NetAddN, self).__init__()
        self.addn = ops.AddN()

    def construct(self, *Z):
        return self.addn(Z)


def test_data_label():
    """
    Feature: Test set inputs in model.
    Description: Test set inputs in model: one data and one label.
    Expectation: Success.
    """
    ds_train = create_dataset(num_data=160)
    net = NetAddN()
    loss = nn.MAELoss()
    opt = None
    input_dyn = Tensor(shape=[16, None], dtype=ms.float32)
    net.set_inputs(input_dyn)
    loss.set_inputs(None, input_dyn)
    model = Model(net, loss, opt)
    model.train(epoch=1, train_dataset=ds_train)


def get_multilabel_data(num, w=2.0, b=3.0):
    for _ in range(num):
        x = np.random.uniform(-10.0, 10.0)
        noise1 = np.random.normal(0, 1)
        noise2 = np.random.normal(-1, 1)
        y1 = x * w + b + noise1
        y2 = x * w + b + noise2
        yield np.array([x]).astype(np.float32), np.array([y1]).astype(np.float32), np.array([y2]).astype(np.float32)


def create_multilabel_dataset(num_data, batch_size=16):
    dataset = ds.GeneratorDataset(list(get_multilabel_data(num_data)), column_names=['data', 'label1', 'label2'])
    dataset = dataset.batch(batch_size)
    return dataset


class MAELossForMultiLabel(nn.LossBase):
    def __init__(self, reduction="mean"):
        super(MAELossForMultiLabel, self).__init__(reduction)
        self.abs = ops.Abs()

    def construct(self, base, target1, target2):
        x1 = self.abs(base - target1)
        x2 = self.abs(base - target2)
        return (self.get_loss(x1) + self.get_loss(x2))/2



class CustomWithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(CustomWithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, data, label1, label2):
        output = self._backbone(data)
        return self._loss_fn(output, label1, label2)


def test_multiple_data():
    """
    Feature: Test set inputs in model.
    Description: Test set inputs in model: multiple data and label.
    Expectation: Success.
    """
    ds_train = create_multilabel_dataset(num_data=160)
    net = NetAddN()
    loss = MAELossForMultiLabel()
    loss_net = CustomWithLossCell(net, loss)
    input_dyn = Tensor(shape=[16, None], dtype=ms.float32)
    loss_net.set_inputs(input_dyn, input_dyn, input_dyn)
    model = Model(network=loss_net, optimizer=None)
    model.train(epoch=1, train_dataset=ds_train)
