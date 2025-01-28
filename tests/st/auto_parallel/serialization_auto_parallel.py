# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import os
import numpy as np
import mindspore as ms
import mindspore.dataset as ds
from mindspore import context, nn, ops, train, get_ckpt_path_with_strategy, load_param_into_net
from mindspore.communication import init
from mindspore.parallel.auto_parallel import AutoParallel
from mindspore.communication.management import get_rank, get_group_size
from mindspore.nn.utils import no_init_parameters
from mindspore import load_checkpoint, save_checkpoint
# from mindspore.train import TFTRegister


context.set_context(mode=context.GRAPH_MODE)
init()
 
step_per_epoch = 4


# Define the network structure.
class Net(nn.Cell):
    def __init__(self, matmul_size, strategy=None):
        super().__init__()
        matmul_np = np.full(matmul_size, 0.5, dtype=np.float32)
        self.matmul_weight = ms.Parameter(ms.Tensor(matmul_np))
        self.matmul = ops.MatMul()
        self.neg = ops.Neg()
        if strategy is not None:
            self.matmul.shard(strategy)
 
    def construct(self, inputs):
        x = self.matmul(inputs, self.matmul_weight)
        x = self.neg(x)
        return x
 

# Create dataset.
def generate_data(x, y):
    input_data = np.zeros((x, y), dtype=np.float32)
    count = 0.01
    for i in range(x):
        for j in range(y):
            input_data[i, j] = count
            count += 0.01
    input_data = input_data / 600
    return input_data


def get_dataset(*inputs):
    def generate():
        for _ in range(step_per_epoch):
            yield inputs
 
    return generate
 
 
def stand_alone_mode_train(network=None, epoch=1, dataset=None):
    network.parallel_mode = "stand_alone"
    net_opt = nn.Momentum(network.trainable_params(), 0.01, 0.9)
    net_loss = nn.SoftmaxCrossEntropyWithLogits(reduction="mean")
    model = ms.Model(network=network, loss_fn=net_loss, optimizer=net_opt)
    model.build(dataset, epoch=epoch)
    
    ckpt_path = "./train_net/stand_alone/rank_{}_ckpt".format(get_rank())
    ckpt_config = train.CheckpointConfig(keep_checkpoint_max=1, integrated_save=False)
    ckpt_callback = train.ModelCheckpoint(prefix="stand_alone", directory=ckpt_path, config=ckpt_config)    
    model.train(epoch=epoch, train_dataset=dataset, callbacks=[ckpt_callback], dataset_sink_mode=False)
 
 
def stand_alone_mode_predict(network=None, predict_data=None):
    network.parallel_mode = "stand_alone"
    checkpoint_filenames = ["./train_net/stand_alone/rank_{}_ckpt/stand_alone-2_4.ckpt".format(i) for i in
                            range(0, get_group_size())]
    param_dict = load_checkpoint(checkpoint_filenames[0])
    param_not_load, _ = load_param_into_net(network, param_dict)
    print(f"param_not_load = {param_not_load}")
 
    model = ms.Model(network)
    predict_result = model.predict(predict_data)
    print(f"standalone_predict {predict_result}")
    return predict_result
 
 
def parallel_mode_train_and_save_checkpoint(network=None, epoch=1, dataset=None, stra_ckpt_file=None):
    network.parallel_mode = "semi_auto_parallel"
    network.save_strategy_file(stra_ckpt_file)

    net_opt = nn.Momentum(network.trainable_params(), 0.01, 0.9)
    net_loss = nn.SoftmaxCrossEntropyWithLogits(reduction="mean")
    model = ms.Model(network=network, loss_fn=net_loss, optimizer=net_opt)
    model.build(dataset, epoch=epoch)
    
    ckpt_path = "./train_net/auto_parallel/rank_{}_ckpt".format(get_rank())
    ckpt_config = train.CheckpointConfig(keep_checkpoint_max=1, integrated_save=False)
    ckpt_callback = train.ModelCheckpoint(prefix="parallel", directory=ckpt_path, config=ckpt_config)   
    # TODO: network.init_parameters_data(auto_parallel_mode=True)
    model.train(epoch=epoch, train_dataset=dataset, callbacks=[ckpt_callback], dataset_sink_mode=False)
 
 
def parallel_mode_get_ckpt_path_with_strategy(network=None):
    ckpt_file = \
        ["./train_net/auto_parallel/rank_{}_ckpt/parallel-2_4.ckpt".format(i) for i in range(0, get_group_size())][0]
    strategy_file = network.save_strategy_file_path
    
    # Find the available checkpoint file and return the paths.
    ckpt_file_new = get_ckpt_path_with_strategy(ckpt_file, strategy_file)
    print(ckpt_file_new)
 
 
def parallel_mode_load_checkpoint_and_predict(network=None, predict_data=None, stra_ckpt_file=None):
    network.parallel_mode = "semi_auto_parallel"
    network.set_dataset_strategy("full_batch")
    network.load_strategy_file(stra_ckpt_file)
 
    model = ms.Model(network)
    checkpoint_filenames = ["./train_net/auto_parallel/rank_{}_ckpt/parallel-2_4.ckpt".format(i) for i in
                            range(0, get_group_size())]
    predict_strategy = model.infer_predict_layout(ms.Tensor(predict_data))
    train_strategy_filename = network.load_strategy_file_path
    ms.load_distributed_checkpoint(network, checkpoint_filenames, predict_strategy, train_strategy_filename)
    predict_result = model.predict(predict_data)
    print(f"auto_parallel_predict {predict_result}")
    return predict_result
 

def compare_params(standalone_params, auto_parallel_params):
    assert np.allclose(standalone_params, auto_parallel_params, atol=1e-3, rtol=1e-3)
 

def stand_alone_net_train():
    np.random.seed(1)
    input_data = generate_data(16, 96)
    label_data = generate_data(16, 16)
    fake_dataset = get_dataset(input_data, label_data)
    dataset = ds.GeneratorDataset(fake_dataset, ["input", "label"])
    standalone_net = Net(matmul_size=(96, 16), strategy=None)
    standalone_net = AutoParallel(standalone_net)
    stand_alone_mode_train(standalone_net, epoch=2, dataset=dataset)
 
 
def stand_alone_net_predict():
    predict_data = ms.Tensor(generate_data(128, 96))
    standalone_net = Net(matmul_size=(96, 16))
    standalone_net = AutoParallel(standalone_net)
    standalone_params = stand_alone_mode_predict(standalone_net, predict_data)
    return standalone_params
 
  
def auto_parallel_net_train():
    np.random.seed(1)
    input_data = generate_data(16, 96)
    label_data = generate_data(16, 16)
    fake_dataset = get_dataset(input_data, label_data)
    dataset = ds.GeneratorDataset(fake_dataset, ["input", "label"])

    strategy = ((1, 4), (4, 1))
    # TODO: with no_init_parameters():
    parallel_net = Net(matmul_size=(96, 16), strategy=strategy)
    parallel_net = AutoParallel(parallel_net)
    stra_ckpt_file = "./train_net/auto_parallel/train_strategy.ckpt"
    parallel_mode_train_and_save_checkpoint(network=parallel_net, epoch=2, dataset=dataset,
                                            stra_ckpt_file=stra_ckpt_file)
 
    # get_ckpt_path_with_strategy
    parallel_mode_get_ckpt_path_with_strategy(parallel_net)
 
 
def auto_parallel_net_predict():
    #  TODO: with no_init_parameters():
    predict_data = ms.Tensor(generate_data(128, 96))
    parallel_net = Net(matmul_size=(96, 16))
    parallel_net = AutoParallel(parallel_net)
    stra_ckpt_file = "./train_net/auto_parallel/train_strategy.ckpt"
    auto_parallel_parms = parallel_mode_load_checkpoint_and_predict(parallel_net, predict_data, stra_ckpt_file)
    return auto_parallel_parms
 

def test_accuracy():
    """
    Feature: compare the accuracy of predict in stand_alone and auto_parallel modes.
    Description: net with strategy in semi auto parallel, print Dump IR parallel detail.
    Expectation: the prediction accuracy meets the requirements, and no exceptions are thrown.
    """
    stand_alone_net_train()
    auto_parallel_net_train()
    standalone_predict = stand_alone_net_predict()
    auto_parallel_predict = auto_parallel_net_predict()
    compare_params(standalone_predict, auto_parallel_predict)
