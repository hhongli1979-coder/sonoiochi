# Copyright 2025 Huawei Technologies Co., Ltd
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

import json
import os
import subprocess
import pytest
import numpy as np

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops.operations as P
from mindspore import context
from mindspore.nn.utils import no_init_parameters
from mindspore.common import Tensor, set_seed
from mindspore.common.api import _pynative_executor
from mindspore.communication.management import init, get_rank
from mindspore.train import Model, CheckpointConfig, ModelCheckpoint, load_checkpoint, load_param_into_net, LossMonitor
from mindspore.parallel.auto_parallel import AutoParallel
from tests.st.auto_parallel.utils.dataset_utils import FakeData
from tests.st.auto_parallel.utils._utils import set_parallel_mode, find_newest_ckpt_file, clean_all_ckpt_files, \
    clear_files_in_directory, compare_params


context.set_context(mode=context.GRAPH_MODE)
init()


class Net(nn.Cell):
    def __init__(self, hidden_size, dp, mp):
        super(Net, self).__init__()
        self.layer_norm = nn.LayerNorm((hidden_size,))
        self.dense1 = nn.Dense(in_channels=hidden_size, out_channels=hidden_size, weight_init="ones").to_float(
            ms.dtype.float16)
        self.dense2 = nn.Dense(in_channels=hidden_size, out_channels=hidden_size, weight_init="ones").to_float(
            ms.dtype.float16)
        self.gelu = P.GeLU()

        self.layer_norm.layer_norm.shard(((dp * mp, 1), (1,), (1,)))
        self.dense1.matmul.shard(((dp, 1), (mp, 1)))
        self.dense1.bias_add.shard(((dp, mp), (mp,)))
        self.gelu.shard(((dp, mp),))
        self.dense2.matmul.shard(((dp, mp), (1, mp)), out_strategy=((dp * mp, 1),))
        self.dense2.bias_add.shard(((dp * mp, 1), (1,)))

    def construct(self, x, label):
        out = self.layer_norm(x)
        out = self.dense1(out)
        out = self.gelu(out)
        out = self.dense2(out)
        return out


# parallel_speed_up_json_config of computation_communication_fusion_level
def set_computation_communication_fusion_level(file_path, level_num):
    if not os.path.exists(file_path):
        cur_json_dir = os.path.dirname(file_path)
        os.makedirs(cur_json_dir, exist_ok=True)
        clear_files_in_directory(cur_json_dir)
        speed_up_json_config = {"computation_communication_fusion_level": level_num}
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(speed_up_json_config, f, ensure_ascii=False, indent=4)
        print(f"Set computation_communication_fusion_level to {level_num}.")
    else:
        print(f"File {file_path} already exists. Skipping the operation.")


# find fusion operator in hwopt_d_end_opt_ge_graph_*.ir
def check_fusion_opt(file_path, check_str, num):
    cmd = ['grep', '-inr', check_str, f"{file_path}/hwopt_d_end_opt_ge_graph_*.ir"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        occurrences = result.stdout.count('\n')
        # Check if the number of occurrences matches the expected number
        assert occurrences == num, f"Expected {num} occurrences, found {occurrences}"
        print(f"Check passed: Found {occurrences} occurrences.")

    except subprocess.CalledProcessError as e:
        print(f"Command failed with error: {e}")
        print(f"Error output: {e.stderr}")
        raise
    except AssertionError as e:
        print(f"Assertion failed: {e}")
        raise


# stand_alone mode
def set_stand_alone_mode(net):
    net = AutoParallel(net)
    # disable pylint too broad Exception
    # pylint: disable=W0212
    net._device_num = 1
    return net


# creat model
def create_train_model(network, optimizer, parallel_config):
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(reduction='mean')
    network = set_parallel_mode(network, parallel_config)
    model = Model(network=network, loss_fn=loss_fn, optimizer=optimizer)
    return model


# save checkpoint when model train
def model_train(model, epoch, dataset, ckpt_path, ckpt_prefix, integral_save, remove_redundancy):
    ckpt_config = CheckpointConfig(save_checkpoint_steps=1,
                                   keep_checkpoint_max=5,
                                   integrated_save=integral_save,
                                   async_save=False,
                                   remove_redundancy=remove_redundancy)
    loss_cb = LossMonitor(1)
    ckpt_callback = ModelCheckpoint(prefix=ckpt_prefix, directory=ckpt_path, config=ckpt_config)
    clean_all_ckpt_files(ckpt_path)
    model.train(epoch=epoch, train_dataset=dataset, callbacks=[ckpt_callback, loss_cb], dataset_sink_mode=False)


# load checkpints files and predict
def load_cpkt_predict(net, parallel_config, checkpoints_dir, *inputs):
    net = set_parallel_mode(net, parallel_config)

    # load param from checkpoints file to net
    newest_checkpoint_file = find_newest_ckpt_file(checkpoints_dir)
    param_dict = load_checkpoint(newest_checkpoint_file)
    param_not_load, _ = load_param_into_net(net, param_dict)
    print("param not load is ", param_not_load, flush=True)

    # predict net
    model = Model(net)
    predict_result = model.predict(*inputs)
    return predict_result


def stand_alone_train_predict(cur_root_dir):
    # stand_alone not set computation_communication_fusion_level
    rank_id = get_rank()
    set_seed(1)

    # dataset
    standalone_dataset = FakeData(size=128, batch_size=128, image_size=(2048,), num_classes=24)

    # save ir graph
    ir_graph_path = f"{cur_root_dir}/graphs"
    clear_files_in_directory(f"{ir_graph_path}/rank_{rank_id}")
    context.set_context(save_graphs=2, save_graphs_path=ir_graph_path)

    # delay init net and opt param
    with no_init_parameters():
        train_net = Net(hidden_size=2048, dp=1, mp=1)
        net_optim = nn.Momentum(params=train_net.trainable_params(), learning_rate=0.01, momentum=0.9)

    # creat train model and set parallel mode
    train_net = set_stand_alone_mode(train_net)
    parallel_config = None
    standalone_model = create_train_model(train_net, net_optim, parallel_config)

    # train net with model
    checkpoints_dir = f"{cur_root_dir}/rank_{rank_id}_ckpt"
    model_train(model=standalone_model, epoch=2, dataset=standalone_dataset, ckpt_path=checkpoints_dir,
                ckpt_prefix="ckpt_standalone", integral_save=True, remove_redundancy=False)

    # predict dataset
    inputs_np = Tensor(np.random.randn(128, 2048).astype(np.float32))
    label_np = Tensor(np.random.randn(128, 2048).astype(np.float32))

    # define predict net
    with no_init_parameters():
        predict_net = Net(hidden_size=2048, dp=1, mp=1)

    # predict net
    predict_net = set_stand_alone_mode(predict_net)
    parallel_config = None
    stand_alone_predict = load_cpkt_predict(predict_net, parallel_config, checkpoints_dir, inputs_np, label_np)
    return stand_alone_predict


def parallel_mode_train_predict(cur_root_dir, level):
    rank_id = get_rank()
    set_seed(1)

    # parallel dataset
    parallel_dataset = FakeData(size=128, batch_size=16, image_size=(2048,), num_classes=24, use_parallel=True)

    # save ir graph
    ir_graph_path = f"{cur_root_dir}/graphs"
    clear_files_in_directory(f"{ir_graph_path}/rank_{rank_id}")
    context.set_context(save_graphs=3, save_graphs_path=ir_graph_path)

    # delay init net and opt param
    with no_init_parameters():
        train_net = Net(hidden_size=2048, dp=1, mp=8)
        net_optim = nn.Momentum(params=train_net.trainable_params(), learning_rate=0.01, momentum=0.9)

    # creat model, semi_auto_parallel set computation_communication_fusion_level: level_num
    train_stra_ckpt_file = f"{cur_root_dir}/train_strategy.ckpt"
    speed_up_json_path = f"{cur_root_dir}/ascend_config/parallel_speed_up.json"
    set_computation_communication_fusion_level(speed_up_json_path, level)
    parallel_config = {"parallel_mode": "semi_auto", "data_strategy": "data_parallel",
                       "save_strategy_file": train_stra_ckpt_file, "ascend_config": speed_up_json_path}
    parallel_model = create_train_model(train_net, net_optim, parallel_config)

    # train net with model
    checkpoints_dir = f"{cur_root_dir}/rank_{rank_id}_ckpt"
    model_train(model=parallel_model, epoch=2, dataset=parallel_dataset, ckpt_path=checkpoints_dir,
                ckpt_prefix="ckpt_parallel", integral_save=True, remove_redundancy=False)

    # predict dataset
    inputs_np = Tensor(np.random.randn(128, 2048).astype(np.float32))
    label_np = Tensor(np.random.randn(128, 2048).astype(np.float32))

    # define predict net
    with no_init_parameters():
        predict_net = Net(hidden_size=2048, dp=1, mp=8)

    # predict net
    predict_stra_ckpt_file = f"{cur_root_dir}/predict_strategy.ckpt"
    parallel_config = {"parallel_mode": "semi_auto", "data_strategy": "data_parallel",
                       "save_strategy_file": predict_stra_ckpt_file}
    semi_auto_predict = load_cpkt_predict(predict_net, parallel_config, checkpoints_dir, inputs_np, label_np)
    return semi_auto_predict


def test_semi_auto_parallel_computation_communication_fusion_level():
    """
    Feature: test transformer_opt(speedup_config_path) of ascend_config.
    Description:
        1. define model train and predict, train net and save checkpoints with model, load param from checkpoint to
        predict net.
        2. case 1 stand_alone mode, train and predict net with model.
        3. case 2 set parallel by auto_parallel interface, train and predict net with model.
           computation_communication_fusion_level is 1, that is disable fusion between compute and communicate.
        4. case 3 set parallel by auto_parallel interface, train and predict net with model.
           computation_communication_fusion_level is 3, that is apply fusion to all nodes.
        5. compare accuracy of predict result of case 2 ~ case 3 with case 1.
        6. check fusion operator in hwopt_d_end_opt_ge_graph_*.ir.
    Expectation:
        1. train and predict ok
        2. the prediction accuracy meets the requirements.
        3. check pass
    """
    # case 1
    stand_alone_root_dir = "./test_ascend_config/stand_alone"
    stand_alone_predict = stand_alone_train_predict(stand_alone_root_dir)
    print("stand_alone predict result is ", stand_alone_predict, flush=True)

    # case 2
    level0 = 0
    semi_auto_level0_root_dir = f"./test_ascend_config/semi_auto_level_{level0}"
    semi_auto_level0_predict = parallel_mode_train_predict(semi_auto_level0_root_dir, level0)
    print("semi_auto_parallel level 0 predict result is ", semi_auto_level0_predict, flush=True)

    # case 3
    level3 = 3
    semi_auto_level3_root_dir = f"./test_ascend_config/semi_auto_level_{level3}"
    semi_auto_level3_predict = parallel_mode_train_predict(semi_auto_level3_root_dir, level3)
    print("semi_auto_parallel level 3 predict result is ", semi_auto_level3_predict, flush=True)

    # compare accuracy, case 1 and case 2, case 1 and case 3
    compare_params(stand_alone_predict, semi_auto_level0_predict)
    compare_params(stand_alone_predict, semi_auto_level3_predict)

    # check_fusion_opt, leve0, level3
    level0_ir_path = f"{semi_auto_level0_root_dir}/graphs/rank_{get_rank()}"
    check_fusion_opt(file_path=level0_ir_path, check_str="MatmulReduceScatter(", num=0)

    level3_ir_path = f"{semi_auto_level3_root_dir}/graphs/rank_{get_rank()}"
    check_fusion_opt(file_path=level3_ir_path, check_str="MatmulReduceScatter(", num=2)


def test_semi_auto_parallel_computation_communication_fusion_level_false():
    """
    Feature: set set_speedup_config_path of ascend_config.
    Description: computation_communication_fusion_level is illegal type.
    Expectation: raise value type error.
    """
    level = "abc"
    semi_auto_level_root_dir = f"./test_ascend_config/semi_auto_level_{level}"

    # semi_auto_parallel set computation_communication_fusion_level:abc
    with pytest.raises(ValueError) as e:
        parallel_mode_train_predict(semi_auto_level_root_dir, level)
        _pynative_executor.sync()
    assert "The value type of computation_communication_fusion_level must be" in str(e.value)
