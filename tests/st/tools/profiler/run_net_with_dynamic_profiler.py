import os
import json
import argparse
import numpy as np

import mindspore as ms
import mindspore.dataset as ds
from mindspore import nn
from mindspore.profiler.dynamic_profiler import DynamicProfilerMonitor
class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.fc = nn.Dense(2, 2)

    def construct(self, x):
        return self.fc(x)


def generator_net():
    for _ in range(20):
        yield np.ones([2, 2]).astype(np.float32), np.ones([2]).astype(np.int32)


def train(net):
    optimizer = nn.Momentum(net.trainable_params(), 1, 0.9)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
    data = ds.GeneratorDataset(generator_net(), ["data", "label"])
    model = ms.train.Model(net, loss, optimizer)
    model.train(1, data)


def train_net_with_dynamic_profiler(output_path, cfg_path, start, stop):
    net = Net()
    step_num = 15
    dp = DynamicProfilerMonitor(cfg_path=cfg_path, output_path=output_path)
    for i in range(step_num):
        train(net)
        if i == 5:
            change_cfg_json(os.path.join(cfg_path, "profiler_config.json"), start, stop)
        dp.step()


def change_cfg_json(json_path, start, stop):
    with open(json_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    data['start_step'] = start
    data['stop_step'] = stop

    with open(json_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run net with dynamic profiler.')
    parser.add_argument('--output_path', type=str)
    parser.add_argument('--cfg_path', type=str)
    parser.add_argument('--start', type=int, default=10)
    parser.add_argument('--stop', type=int, default=15)
    args = parser.parse_args()
    train_net_with_dynamic_profiler(output_path=args.output_path, cfg_path=args.cfg_path, start=args.start, stop=args.stop)
