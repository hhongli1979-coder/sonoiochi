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
"""Test."""
import os
import ast
import argparse
import json
import numpy as np

from mindspore import context, load_distributed_checkpoint
import mindspore.nn as nn
from mindspore.common.tensor import Tensor
from mindspore.train.model import Model
import mindspore.common.dtype as mstype
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.communication import management as MultiAscend
from mindspore.context import ParallelMode
from mindspore.parallel import set_algo_parameters

from src.config import finetune_test_distrubute, finetune_eval_distrubute
from eval import run_eval, create_ckpt_file_list

device_id = int(os.getenv("DEVICE_ID"))
rank_size = os.getenv('RANK_SIZE')
context.set_context(mode=context.GRAPH_MODE,
                    save_graphs=False,
                    device_target="Ascend",
                    device_id=device_id)



def set_parallel_env():
    r"""
    Parallel environment.
    """
    context.reset_auto_parallel_context()
    MultiAscend.init()

    context.set_auto_parallel_context(parallel_mode=ParallelMode.SEMI_AUTO_PARALLEL,
                                      device_num=MultiAscend.get_group_size(),
                                      gradients_mean=True,
                                      full_batch=True)
    set_algo_parameters(elementwise_op_strategy_follow=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CPM inference")
    parser.add_argument('--dev_dataset', type=str, default="", help="dev_dataset path.")
    parser.add_argument("--dev_data_path", type=str, default="/disk0/zjc/dataset/finetune_0525/dev.json",
                        help='dev_json path.')
    parser.add_argument('--test_dataset', type=str, default="", help="test_dataset path.")
    parser.add_argument("--test_data_path", type=str, default="/disk0/zjc/dataset/finetune_0525/test.json",
                        help='test_json path.')
    parser.add_argument('--ckpt_path_doc', type=str, default="", help="checkpoint path document.")
    parser.add_argument('--ckpt_partition', type=int, default=8, help="Number of checkpoint partition.")
    parser.add_argument("--distribute", type=ast.literal_eval, default=False, help='2P evaluating')
    parser.add_argument("--has_train_strategy", type=ast.literal_eval, default=True,
                        help='has distributed training strategy')

    args_eval = parser.parse_args()
    if args_eval.distribute:
        set_parallel_env()
        print("Start validation on 2 devices.")
    else:
        print("Start validation on 1 device.")
    
    args_eval.dataset = args_eval.dev_dataset
    args_eval.data_path = args_eval.dev_data_path
    if args_eval.has_train_strategy:
        train_strategy_list = create_ckpt_file_list(args_eval, train_strategy="train_strategy.ckpt")
        context.set_auto_parallel_context(
            strategy_ckpt_load_file=train_strategy_list[0]
        )
    
    result_dev = []
    for i in range(4, 11):
        ckpt_file_list_dev = create_ckpt_file_list(args_eval, i)
        print("Get checkpoint file lists++++", ckpt_file_list_dev, flush=True)
        result_i = run_eval(args_eval, finetune_eval_distrubute, ckpt_file_list_dev)
        print("+++++ i=", i, ", dev_dataset Accuracy: ", result_i)
        result_dev.append(result_i)
    print("++++ The accuracy of each checkpoint on the validation dataset is:", result_dev)
    print("++++ Then we take the model with the highest accuracy on the validation dataset to predict on the test dataset.")
    
    index_max_dev = result_dev.index(max(result_dev)) + 1
    ckpt_file_list_test = create_ckpt_file_list(args_eval, index_max_dev)
    args_eval.dataset = args_eval.test_dataset
    args_eval.data_path = args_eval.test_data_path
    result = run_eval(args_eval, finetune_test_distrubute, ckpt_file_list_test)
    print("++++ Accuracy on test dataset is: ", result)
    