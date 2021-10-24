import numpy as np
import pytest
from mindspore import nn, context
from mindspore import ops as P
from mindspore.train import DatasetHelper, connect_network_with_dataset
import mindspore.dataset as ds
from .test_getnext_dynamic_pipeline import dataset_generator
from tests.st.dynamic_shape.test_getnext_dynamic_pipeline import dataset_generator
from dynamic_shape.test_getnext_dynamic_pipeline import dataset_generator
def _exec_preprocess(network, is_train, dataset, dataset_sink_mode, sink_size=-1,epoch_num=1, dataset_helper=None):
    if dataset_sink_mode and not is_train:
        dataset.__loop_size__ = 1
    if dataset_helper is None:
        dataset_helper = DatasetHelper(dataset, dataset_sink_mode, sink_size,epoch_num)
    if dataset_sink_mode:
        network = connect_network_with_dataset(network, dataset_helper)
    network.set_train(is_train)
    return dataset_helper, network

def _eval_dataset_sink_process(network, valid_dataset):
    dataset_helper, eval_network = _exec_preprocess(network, is_train=False,dataset=valid_dataset,dataset_sink_mode=True)
    for inputs1, inputs2 in zip(dataset_helper,valid_dataset.create_dict_iterator()):
        outputs = eval_network(*inputs1)
        for elem1, (_, elem2) in zip(outputs, inputs2.items()):
            assert elem1.shape == elem2.shape


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.ApplyRMSPropD = P.ApplyRMSPropD()

    def construct(self, x1, x2, x3, x4, x5):
        x1 = self.ApplyRMSPropD(x1)
        x2 = self.ApplyRMSPropD(x2)
        x3 = self.ApplyRMSPropD(x3)
        x3 = self.ApplyRMSPropD(x3)
        x4 = self.ApplyRMSPropD(x4)
        x5 = self.ApplyRMSPropD(x5)
        return x1, x2, x3, x4, x5


def test_dynamic_relu():
    network = Net()
    dataset = ds.GeneratorDataset(dataset_generator, ["data1", "data2", "data3","data4", "data5"])
    dataset.set_dynamic_columns(columns={"data1": [32, None], "data2": [32, None,None, 3],"data3": [32], "data4": [32, None, 8], "data5": [32,8, 8]})

    _eval_dataset_sink_process(network, dataset)