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
"""Eval."""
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
from mindspore.train.serialization import load_checkpoint, load_param_into_net, export
from mindspore.communication import management as MultiAscend
from mindspore.context import ParallelMode
from mindspore.parallel import set_algo_parameters

from src.cpm_train import VirtualDatasetOneInputCell
from src.config import finetune_eval_distrubute
from eval import set_parallel_env, CPM_LAYER, CPMForInfer, create_ckpt_file_list

device_id = int(os.getenv("DEVICE_ID"))
rank_size = os.getenv('RANK_SIZE')
context.set_context(mode=context.GRAPH_MODE,
                    save_graphs=False,
                    device_target="Ascend",
                    device_id=device_id)


def run_eval(args, config_eval):
    """
    Building infer pipeline
    """
    cpm_model = CPM_LAYER(config_eval)
    if args.distribute:
        cpm_model = VirtualDatasetOneInputCell(cpm_model)
    if not args.has_train_strategy:
        weights = load_checkpoint(args.ckpt_path)
        can_be_loaded = {}
        print("+++++++loading weights+++++")
        for name, _ in weights.items():
            print('oldname:           ' + name)
            if 'cpm_model.' not in name:
                can_be_loaded['cpm_model.' + name] = weights[name]

                print('newname: cpm_model.' + name)
            else:
                can_be_loaded[name] = weights[name]
        print("+++++++loaded weights+++++")
        load_param_into_net(cpm_model, parameter_dict=can_be_loaded)

    infer_net = CPMForInfer(network=cpm_model,
                            batch_size=config_eval.batch_size,
                            seq_length=config_eval.seq_length,
                            vocab_size=config_eval.vocab_size,
                            config=config_eval)

    model = Model(infer_net)
    if args.has_train_strategy:
        fake_input_ids = Tensor(np.ones((config_eval.batch_size, config_eval.seq_length)), mstype.int64)
        fake_position_ids = Tensor(np.random.randint(0, 10, [config_eval.batch_size, config_eval.seq_length]),
                                   mstype.int64)
        fake_attention_mask = Tensor(
            np.random.randn(config_eval.batch_size, config_eval.seq_length, config_eval.seq_length), mstype.float16)
        fake_loss_mask = Tensor(np.random.randn(config_eval.batch_size, config_eval.seq_length), mstype.float16)
        predict_layout = model.infer_predict_layout(fake_input_ids,
                                                    fake_position_ids,
                                                    fake_attention_mask,
                                                    fake_loss_mask)
        ckpt_file_list = create_ckpt_file_list(args)
        print("Get checkpoint file lists++++", ckpt_file_list, flush=True)
        print("Start to load distributed checkpoint", flush=True)
        load_distributed_checkpoint(infer_net, ckpt_file_list, predict_layout)

    input_ids = Tensor(np.ones((config_eval.batch_size, config_eval.seq_length)), mstype.int64)
    position_ids = Tensor(np.random.randint(0, 10, [config_eval.batch_size, config_eval.seq_length]),
                          mstype.int64)
    attention_mask = Tensor(np.random.randn(config_eval.batch_size, config_eval.seq_length, config_eval.seq_length),
                            mstype.float16)
    loss_mask = Tensor(np.random.randn(config_eval.batch_size, config_eval.seq_length),
                       mstype.float16)
    export(infer_net, input_ids, position_ids, attention_mask, loss_mask, file_name=args.file_name, file_format=args.file_format)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CPM inference")
    parser.add_argument('--ckpt_path_doc', type=str, default="", help="checkpoint path document.")
    parser.add_argument('--ckpt_partition', type=int, default=8, help="Number of checkpoint partition.")
    parser.add_argument("--distribute", type=ast.literal_eval, default=False, help='2P evaluating')
    parser.add_argument("--has_train_strategy", type=ast.literal_eval, default=True,
                        help='has distributed training strategy')

    args_eval = parser.parse_args()
    set_parallel_env(args_eval)
    print("Staring evaluating on 2 devices")
    run_eval(args_eval, finetune_eval_distrubute)
