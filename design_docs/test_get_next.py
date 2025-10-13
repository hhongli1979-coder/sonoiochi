import mindspore as ms
from mindspore import ops
from mindspore import dataset as ds
from mindspore import dtype as mstype
from mindspore import nn

import numpy as np

ms.set_context(mode=ms.GRAPH_MODE)
ms.set_deterministic(True)
np.random.seed(1)

# link and commands
# https://www.mindspore.cn/tutorials/zh-CN/r2.7.0/train_availability/fault_recover.html
# https://www.mindspore.cn/docs/zh-CN/r2.7.0/api_python/ops/mindspore.ops.GetNext.html
# https://www.mindspore.cn/docs/zh-CN/r2.7.0/api_python/mindspore/mindspore.connect_network_with_dataset.html
# https://www.mindspore.cn/docs/zh-CN/r2.7.0/api_python/mindspore/mindspore.DatasetHelper.html


def test_get_next():
    data_path = "MNIST_Data/train/"
    train_dataset = ds.MnistDataset(data_path, num_samples=10)
    dataset_helper = ms.DatasetHelper(train_dataset, dataset_sink_mode=True)
    dataset = dataset_helper.iter.dataset
    dataset_types, dataset_shapes = dataset_helper.types_shapes()
    queue_name = dataset.__transfer_dataset__.queue_name
    get_next = ops.GetNext(dataset_types, dataset_shapes, len(dataset_types), queue_name)
    data, label = get_next()
    relu = ops.ReLU()
    result = relu(data.astype(mstype.float32))

    print(result.shape)
    print('output norm =', np.linalg.norm(result.asnumpy()))


class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.dense = nn.Dense(10, 5)
    
    def construct(self, x, y):
        return self.dense(x)


def test_connect():
    data = {"x": np.float32(np.random.rand(64, 10)), "y": np.random.randint(0, 5, (64,))}
    train_dataset = ds.NumpySlicesDataset(data=data, shuffle=False, num_parallel_workers=1).batch(8)
    print(f'train_dataset.size = {len(train_dataset)}')
    dataset_helper = ms.DatasetHelper(train_dataset, dataset_sink_mode=True, sink_size=1)
    net = Net()
    net_with_dataset = ms.connect_network_with_dataset(net, dataset_helper)
    for i in range(len(train_dataset)):
        for input in dataset_helper:
            # print(type(input))
            output = net_with_dataset(*input)
            # output = net_with_dataset()     # 这样写编译也不会报错
            print(output.asnumpy().shape, np.linalg.norm(output.asnumpy()))
            # dataset_helper.continue_send()

