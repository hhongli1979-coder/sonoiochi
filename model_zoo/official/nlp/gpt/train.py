# Copyright 2020 Huawei Technologies Co., Ltd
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
from mindspore import context
from mindspore.train.model import Model
import mindspore.communication.management as D
import mindspore.nn as nn
from mindspore.train.callback import TimeMonitor, ModelCheckpoint, CheckpointConfig
from mindspore.nn.wrap.loss_scale import DynamicLossScaleUpdateCell
from mindspore.common import set_seed
from src.dataset import create_dataset
from src.gpt import GPT, GPTWithLoss, CrossEntropyLoss
from src.gpt_wrapcell import GPTTrainOneStepWithLossScaleCell, GPTTrainAccuStepsWithLossScaleCell, \
                             VirtualDatasetOneInputCell, LossCallBack, TimeCallBack
from src.utils import LearningRate
from src.model_gpt import Model_GPT
from src.config import cfg, gpt_net_cfg


def run_train():
    """train function for GPT"""
    parser = argparse.ArgumentParser(description="GPT training")
    parser.add_argument('--device_id', type=int, default=0, help="Device id, default is 0.")
    parser.add_argument("--device_num", type=int, default=1, help="Use device nums, default is 1.")
    parser.add_argument("--distribute", type=str, default="false", choices=["true", "false"],
                        help="Run distribute, default is false.")
    parser.add_argument("--data_path", type=str, default="", help="Data path of your MindRecord files.")

    args_opt = parser.parse_args()
    device_id = int(os.getenv("DEVICE_ID"))
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=device_id,
                        reserve_class_name_in_scope=False, variable_memory_max_size="30GB")
    if args_opt.distribute == "true":
        D.init()
        device_num = args_opt.device_num
        assert device_num == cfg.data_parallel_num * cfg.model_parallel_num
        rank = device_id % device_num
        print("device_id is {}, rank_id is {}".format(device_id, rank))

        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(parallel_mode=cfg.parallel_mode, gradients_mean=cfg.gradients_mean,
                                          device_num=device_num, full_batch=cfg.full_batch,
                                          enable_parallel_optimizer=cfg.enable_parallel_optimizer,
                                          grad_accumulation_step=cfg.grad_accumulation_step)

    else:
        rank = 0
        device_num = 1

    gpt = GPT(gpt_net_cfg)
    loss = CrossEntropyLoss(gpt_net_cfg)
    gpt_with_loss = GPTWithLoss(gpt_net_cfg, gpt, loss)
    gpt_with_loss = VirtualDatasetOneInputCell(gpt_with_loss)
    if cfg.full_batch:
        ds = create_dataset(cfg.per_batch_size*device_num, data_path=args_opt.data_path)
    else:
        ds = create_dataset(cfg.per_batch_size, data_path=args_opt.data_path, device_num=device_num, rank=rank)

    epoch_num = cfg.epoch_size
    step_per_epoch = ds.get_dataset_size()

    lr = LearningRate(learning_rate=cfg.start_lr,
                      end_learning_rate=cfg.end_lr,
                      warmup_steps=cfg.warmup_steps,
                      decay_steps=cfg.decay_steps)

    decay_filter = cfg.decay_filter
    params = gpt.trainable_params()
    decay_params = list(filter(decay_filter, params))
    other_params = list(filter(lambda x: not decay_filter(x), params))
    group_params = [{'params': decay_params, 'weight_decay': cfg.weight_decay},
                    {'params': other_params, 'weight_decay': 0.0},
                    {'order_params': params}]

    if cfg.optimizer == "Lamb":
        optimizer = nn.Lamb(group_params, learning_rate=lr)
    else:
        optimizer = nn.AdamWeightDecay(group_params, learning_rate=lr)

    callback_size = cfg.grad_accumulation_step if cfg.grad_accumulation_step > 1 else cfg.sink_size
    actual_epoch_num = int(epoch_num * step_per_epoch/callback_size)
    if cfg.grad_accumulation_step > 1:
        callback = [TimeCallBack(1), LossCallBack(-1)]
    else:
        callback = [TimeMonitor(callback_size), LossCallBack(callback_size)]

    config_ck = CheckpointConfig(save_checkpoint_steps=cfg.save_checkpoint_steps,
                                 keep_checkpoint_max=cfg.keep_checkpoint_max, integrated_save=cfg.integrated_save)
    ckpoint_cb = ModelCheckpoint(prefix="GPT", config=config_ck)
    callback.append(ckpoint_cb)

    update_cell = DynamicLossScaleUpdateCell(loss_scale_value=cfg.loss_scale_value,
                                             scale_factor=cfg.scale_factor,
                                             scale_window=cfg.scale_window)

    if cfg.grad_accumulation_step > 1:
        gpt_with_grads = GPTTrainAccuStepsWithLossScaleCell(gpt_with_loss, optimizer=optimizer,
                                                            scale_update_cell=update_cell)
        model = Model_GPT(gpt_with_grads)
        model.train(actual_epoch_num, ds, callbacks=callback)
    else:
        gpt_with_grads = GPTTrainOneStepWithLossScaleCell(gpt_with_loss, optimizer=optimizer,
                                                          scale_update_cell=update_cell)
        model = Model(gpt_with_grads)
        model.train(actual_epoch_num, ds, callbacks=callback, sink_size=callback_size)


if __name__ == "__main__":
    set_seed(12315)
    run_train()
