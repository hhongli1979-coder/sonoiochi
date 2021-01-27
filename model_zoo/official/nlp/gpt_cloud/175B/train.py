# Copyright 2021 Huawei Technologies Co., Ltd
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
"""
GPT train script
"""

import os
import argparse
import json
import math
import time
#import numpy as np
import moxing as mox
from pathlib2 import Path
from mindspore import context
from mindspore.train.model import Model
import mindspore.communication.management as D
from mindspore.context import ParallelMode
import mindspore.nn as nn
from mindspore.train.callback import TimeMonitor, ModelCheckpoint, CheckpointConfig, Callback
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
import mindspore.common.dtype as mstype
from mindspore.parallel._cost_model_context import _set_multi_subgraphs
from mindspore.parallel import set_algo_parameters
import mindspore
#from mindspore.common import set_seed
from dataset import create_dataset
from gpt import GPT, GPTWithLoss, CrossEntropyLoss
from gpt_wrapcell import GPTTrainOneStepWithLossScaleCell, GPTTrainAccuStepsWithLossScaleCell, VirtualDatasetOneInputCell
from utils import GPTConfig, LearningRate
from model_gpt import Model_GPT


def read_rank_table(load_rank_table_path):
    with open(load_rank_table_path) as f:
        rank_table = json.load(f)
    return rank_table


def dump_rank_table(dump_json, dump_rank_table_path):
    with open(dump_rank_table_path, "w") as f:
        json.dump(dump_json, f)


def sorted_rank_table_by_server(load_rank_table_path, dump_rank_table_path):
    rank_table = read_rank_table(load_rank_table_path)
    server_list = rank_table['server_list']
    server_list.sort(key=lambda x: x['server_id'])
    rank_id = 0
    for item in server_list:
        for ids in item['device']:
            ids['rank_id'] = str(rank_id)
            rank_id += 1
    rank_table['server_list'] = server_list
    print("==================sorted rank table==================", flush=True)
    print(rank_table, flush=True)
    print("=====================================================", flush=True)
    dump_rank_table(rank_table, dump_rank_table_path)


def reset_env(origin_rank_table_path, sorted_rank_table_path):
    origin_rank_table = read_rank_table(origin_rank_table_path)
    sorted_rank_table = read_rank_table(sorted_rank_table_path)
    device_id = int(os.getenv("DEVICE_ID"))
    rank_id = int(os.getenv('RANK_ID'))
    server_index = (rank_id - device_id) // 8
    server_id = origin_rank_table["server_list"][server_index]['server_id']
    sorted_server_id_list = [
        val['server_id'] for val in sorted_rank_table['server_list']
    ]
    new_server_index = sorted_server_id_list.index(server_id)
    if sorted_rank_table['server_list'][new_server_index][
            'server_id'] != server_id:
        raise ValueError
    new_rank_id = sorted_rank_table['server_list'][new_server_index]['device'][
        device_id]['rank_id']
    print("====now new rank id is ", new_rank_id, flush=True)
    os.environ['RANK_ID'] = str(new_rank_id)


class LossCallBack(Callback):
    """
    Monitor the loss in training.
    If the loss in NAN or INF terminating training.
    Note:
        if per_print_times is 0 do not print loss.
    Args:
        per_print_times (int): Print loss every times. Default: 1.
    """
    def __init__(self, dataset_size=-1, local_rank=0):
        super(LossCallBack, self).__init__()
        self._dataset_size = dataset_size
        self.local_rank = local_rank

    def step_end(self, run_context):
        """
        Print loss after each step
        """
        cb_params = run_context.original_args()
        if self._dataset_size > 0 and self.local_rank % 8 == 0:
            percent, epoch_num = math.modf(cb_params.cur_step_num /
                                           self._dataset_size)
            if percent == 0:
                percent = 1
                epoch_num -= 1
            print(
                "local_rank: {}, epoch: {}, step: {}, output is {}, overflow is {}, scale is {}"
                .format(int(self.local_rank), int(epoch_num),
                        cb_params.cur_step_num,
                        cb_params.net_outputs[0].asnumpy(),
                        cb_params.net_outputs[1].asnumpy(),
                        cb_params.net_outputs[2].asnumpy()))


class accuracy_test(Callback):
    def __init__(self, target_save_dir, upload_frequence):
        self.total_num = 0
        self.acc_num = 0
        self.target_save_dir = target_save_dir
        self.upload_frequence = upload_frequence
        self.ckpt_index = 0

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        if cb_params.cur_epoch_num % self.upload_frequence == 0:
            print("Find ckpt dirs: ", os.listdir("/cache/ckpt"))
            model_save_ckpt = sorted([
                val for val in os.listdir("/cache/ckpt")
                if val.endswith("ckpt")
            ])
            target_path = os.path.join(
                self.target_save_dir,
                model_save_ckpt[-1] + "-{}".format(self.ckpt_index))
            print("Start to upload ckpt, ckpt name list is:", model_save_ckpt,
                  'target dir is:', target_path)
            mox.file.copy_parallel(src_url="/cache/ckpt/" +
                                   model_save_ckpt[-1],
                                   dst_url=target_path)
            print("Upload ckpt succeed!")

            # update meta file
            model_save_meta = sorted([
                val for val in os.listdir("/cache/ckpt")
                if val.endswith("meta")
            ])
            target_path = os.path.join(
                self.target_save_dir,
                model_save_meta[-1] + "-{}".format(self.ckpt_index))
            print("Start to upload meta, meta name list is:", model_save_meta,
                  'target dir is:', target_path)
            mox.file.copy_parallel(src_url="/cache/ckpt/" +
                                   model_save_meta[-1],
                                   dst_url=target_path)
            print("Upload meta succeed!")

            self.ckpt_index += 1


project_root = os.path.abspath(
    os.path.dirname(os.path.realpath(__file__)) + os.path.sep + "..")
print('project_root:', project_root)


def run_train():
    """train function for GPT"""
    parser = argparse.ArgumentParser(description="GPT training")
    parser.add_argument('--device_id',
                        type=int,
                        default=0,
                        help="Device id, default is 0.")
    parser.add_argument("--device_num",
                        type=int,
                        default=128,
                        help="Use device nums, default is 1.")
    parser.add_argument("--distribute",
                        type=str,
                        default="false",
                        choices=["true", "false"],
                        help="Run distribute, default is false.")
    parser.add_argument("--optimizer",
                        type=str,
                        default="adam",
                        choices=["adam", "lamb"],
                        help="select which optimizer to be used, default adam")
    parser.add_argument("--epoch_size",
                        type=int,
                        default=2,
                        help="Epoch size, default is 10.")
    parser.add_argument("--warmup_step",
                        type=int,
                        default=4000,
                        help="Warmup step, default is 10000.")
    parser.add_argument("--start_lr",
                        type=float,
                        default="1e-4",
                        help="Start learning rate, default is 5e-5.")
    parser.add_argument("--end_lr",
                        type=float,
                        default="1e-7",
                        help="End learning rate, default is 1e-10.")
    parser.add_argument("--sink_size",
                        type=int,
                        default=1,
                        help="Sink size for every iteration, default is 100")
    parser.add_argument('--data_url',
                        required=True,
                        default=None,
                        help='Location of data.')
    parser.add_argument('--train_url',
                        required=True,
                        default=None,
                        help='Location of training outputs.')
    parser.add_argument('--whl_pkg',
                        type=str,
                        default='',
                        help='Location of mindspore whl.')

    args_opt = parser.parse_args()
    EXEC_PATH = os.path.join(project_root, 'yaoyifan_verify')
    device_id = int(os.getenv("DEVICE_ID"))
    rank_id_str = os.getenv('RANK_ID', '0')
    rank_id = int(
        rank_id_str[rank_id_str.rfind('-') +
                    1:])  # 'RANK_ID': 'job24535502-job-facereidtome-hn-0/1'
    print('rank_id:{}'.format(rank_id), "rank_id str:{}".format(rank_id_str))
    device_id = int(os.getenv('DEVICE_ID'))
    local_rank = rank_id
    print('local_rank:{}, device id:{}'.format(local_rank, device_id))

    if local_rank % 8 == 0:
        print('MindSpore path:', mindspore)
        print("Modify the time out from 300 to 30000")
        tbe_path = "/usr/local/ma/python3.7/lib/python3.7/site-packages/mindspore" \
                   "/_extends/parallel_compile/tbe_compiler/tbe_process.py"
        os.system(
            "sed -i 's/300/30000/g' " + tbe_path
        )
        os.system(
            "sed -i 's/330/33000/g' " + tbe_path
        )
        print("begin download dataset", flush=True)
        cache_url = '/cache/Data/'
        if not os.path.exists(cache_url):
            Path(cache_url).mkdir(parents=True, exist_ok=True)
        mox.file.copy_parallel(src_url=args_opt.data_url,
                               dst_url='/cache/Data')
        print("Dataset download succeed!", flush=True)

        os.environ['HCCL_CONNECT_TIMEOUT'] = "6000"
        os.system('ulimit -s 102400')
        print("setting env success.")
        #extra_proxy = '-i http://100.125.33.126:8888/repository/pypi/simple --trusted-host=100.125.33.126'
        #if args_opt.whl_pkg != '':
        #  os.system('yes | pip uninstall mindspore-ascend')
        #  me_whl = args_opt.whl_pkg
        #  me_whl_cache = me_whl.replace('s3://', '/cache/')
        #  mox.file.copy_parallel(src_url=me_whl, dst_url=me_whl_cache)
        #  os.system('pip install {} {}'.format(me_whl_cache, extra_proxy))
        #  print("install mindspore success.")
        # 刷包或下载数据集结束后，写一个文件来表示下载成功
        f = open("%s/install.txt" % (EXEC_PATH), 'w')
        f.close()
    # 此处用于阻塞其他进程，直到刷包以及下载数据集完成为止
    while not os.path.exists("%s/install.txt" % (EXEC_PATH)):
        time.sleep(1)
    print('local_rank:{}, device id:{} start to run...'.format(
        local_rank, device_id),
          flush=True)

    context.set_context(save_graphs=False,
                        mode=context.GRAPH_MODE,
                        device_target="Ascend",
                        device_id=device_id)
    context.set_context(variable_memory_max_size="30GB")
    if args_opt.distribute == "true":
        D.init()
        device_num = D.get_group_size()
        rank = D.get_rank()
        print("device_id is {}, rank_id is {}, device_num is {}".format(
            device_id, rank, device_num))

        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(
            parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
            gradients_mean=True,
            device_num=device_num,
            full_batch=True,
            enable_parallel_optimizer=True,
            grad_accumulation_step=1)
        set_algo_parameters(elementwise_op_strategy_follow=True)
        _set_multi_subgraphs()

    else:
        rank = 0
        device_num = 1

    data_parallel_num = 4
    config = GPTConfig(
        data_parallel_num=data_parallel_num,
        model_parallel_num=int(device_num / data_parallel_num),
        batch_size=16,
        seq_length=1024,
        vocab_size=50304,
        embedding_size=12288,  #353M   8B
        num_layers=96,
        num_heads=128,
        expand_ratio=4,
        post_layernorm_residual=False,
        dropout_rate=0.1,
        compute_dtype=mstype.float16,
        use_past=False)
    print("===config is: ", config, flush=True)
    gpt = GPT(config)
    loss = CrossEntropyLoss(config)
    gpt_with_loss = GPTWithLoss(config, gpt, loss)
    gpt_with_loss = VirtualDatasetOneInputCell(gpt_with_loss)
    # full batch
    ds = create_dataset(config.batch_size, data_path="/cache/Data")

    epoch_num = args_opt.epoch_size
    step_per_epoch = ds.get_dataset_size()
    #args_opt.warmup_step = int(epoch_num * step_per_epoch * 0.01)
    print("=====args_opt is: ", args_opt, flush=True)
    lr = LearningRate(learning_rate=args_opt.start_lr,
                      end_learning_rate=args_opt.end_lr,
                      warmup_steps=args_opt.warmup_step,
                      decay_steps=200000,
                      lr_scale=1)

    #decay_steps=epoch_num*step_per_epoch)

    decay_filter = lambda x: 'layernorm' not in x.name.lower() and "bias" not in x.name.lower()
    params = gpt.trainable_params()
    decay_params = list(filter(decay_filter, params))
    other_params = list(filter(lambda x: not decay_filter(x), params))
    group_params = [{
        'params': decay_params,
        'weight_decay': 1e-2
    }, {
        'params': other_params,
        'weight_decay': 0.0
    }, {
        'order_params': params
    }]
    if args_opt.optimizer == "lamb":
        optimizer = nn.Lamb(group_params, learning_rate=lr)
    else:
        optimizer = nn.AdamWeightDecay(group_params, learning_rate=lr)

    callback_size = args_opt.sink_size
    actual_epoch_num = int(epoch_num * step_per_epoch / callback_size)
    if context.get_auto_parallel_context("grad_accumulation_step") > 1:
        callback = [
            TimeMonitor(),
            LossCallBack(-1, local_rank)
        ]
    else:
        callback = [
            TimeMonitor(callback_size),
            LossCallBack(callback_size, local_rank)
        ]

    # only card 0 will save ckpt
    if local_rank == 0:
        save_steps = 10000
        # create dir for ckpt
        if not os.path.exists("/cache/ckpt"):
            Path("/cache/ckpt").mkdir(parents=True, exist_ok=True)
        config_ck = CheckpointConfig(save_checkpoint_steps=save_steps,
                                     keep_checkpoint_max=1,
                                     integrated_save=False)
        ckpoint_cb = ModelCheckpoint(prefix="GPT2",
                                     directory="/cache/ckpt",
                                     config=config_ck)
        callback.append(ckpoint_cb)

        accuracy_cb = accuracy_test(target_save_dir=args_opt.train_url,
                                    upload_frequence=save_steps * 1 //
                                    callback_size)
        callback.append(accuracy_cb)

    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=math.pow(2, 32),
                                             scale_factor=2,
                                             scale_window=100)

    print("=====dataset size: ", ds.get_dataset_size(), flush=True)
    if context.get_auto_parallel_context("grad_accumulation_step") > 1:
        gpt_with_grads = GPTTrainAccuStepsWithLossScaleCell(
            gpt_with_loss, optimizer=optimizer, scale_update_cell=update_cell)
        model = Model_GPT(gpt_with_grads)
        model.train(actual_epoch_num,
                    ds,
                    callbacks=callback,
                    dataset_sink_mode=True)
    else:
        gpt_with_grads = GPTTrainOneStepWithLossScaleCell(
            gpt_with_loss, optimizer=optimizer, scale_update_cell=update_cell)
        model = Model(gpt_with_grads)
        model.train(actual_epoch_num,
                    ds,
                    callbacks=callback,
                    sink_size=callback_size,
                    dataset_sink_mode=True)
    ######################################
    #count = 0
    #for item in ds.create_dict_iterator(output_numpy=True):
    #  print("sample: {}".format(item))
    #  count += 1
    #  if count == 100:
    #    break
    ######################################


if __name__ == "__main__":
    #origin_rank_table_path = os.getenv('RANK_TABLE_FILE')
    #code_path = os.path.join(project_root, 'yaoyifan_verify')
    #device_id = os.getenv("DEVICE_ID")
    #rank_table_name = "rank_table_" + device_id + ".json"
    #sorted_rank_table_path = os.path.join(code_path, rank_table_name)
    #sorted_rank_table_by_server(origin_rank_table_path, sorted_rank_table_path)
    #reset_env(origin_rank_table_path, sorted_rank_table_path)
    #time.sleep(60)
    #new_rank_table_path = os.path.join(code_path, "rank_table_0.json")
    #os.environ['RANK_TABLE_FILE'] = new_rank_table_path
    #os.environ['MINDSPORE_HCCL_CONFIG_PATH'] = new_rank_table_path
    #set_seed(12315)
    #np.random.seed(10)
    run_train()
