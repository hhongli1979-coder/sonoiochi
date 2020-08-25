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
import time
import numpy as np

from mindspore import context
from mindspore import nn
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.train.model import ParallelMode
from mindspore.parallel._auto_parallel_context import auto_parallel_context
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, Callback
from mindspore.communication.management import get_group_size, get_rank, init



class Monitor(Callback):
    """
    Monitor loss and time.

    Args:
        lr_init (numpy array): train lr

    Returns:
        None

    Examples:
        >>> Monitor(100,lr_init=Tensor([0.05]*100).asnumpy())
    """

    def __init__(self, lr_init=None):
        super(Monitor, self).__init__()
        self.lr_init = lr_init
        self.lr_init_len = len(lr_init)

    def epoch_begin(self, run_context):
        self.losses = []
        self.epoch_time = time.time()

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()

        epoch_mseconds = (time.time() - self.epoch_time) * 1000
        per_step_mseconds = epoch_mseconds / cb_params.batch_num
        print("epoch time: {:5.3f}, per step time: {:5.3f}, avg loss: {:5.3f}".format(epoch_mseconds,
                                                                                      per_step_mseconds,
                                                                                      np.mean(self.losses)))

    def step_begin(self, run_context):
        self.step_time = time.time()

    def step_end(self, run_context):
        cb_params = run_context.original_args()
        step_mseconds = (time.time() - self.step_time) * 1000
        step_loss = cb_params.net_outputs

        if isinstance(step_loss, (tuple, list)) and isinstance(step_loss[0], Tensor):
            step_loss = step_loss[0]
        if isinstance(step_loss, Tensor):
            step_loss = np.mean(step_loss.asnumpy())

        self.losses.append(step_loss)
        cur_step_in_epoch = (cb_params.cur_step_num - 1) % cb_params.batch_num

        print("epoch: [{:3d}/{:3d}], step:[{:5d}/{:5d}], loss:[{:5.3f}/{:5.3f}], time:[{:5.3f}], lr:[{:5.3f}]".format(
            cb_params.cur_epoch_num -
            1, cb_params.epoch_num, cur_step_in_epoch, cb_params.batch_num, step_loss,
            np.mean(self.losses), step_mseconds, self.lr_init[cb_params.cur_step_num - 1]))

def switch_precision(net, data_type=mstype.float16):
    net.to_float(data_type)
    for _, cell in net.cells_and_names():
        if isinstance(cell, nn.Dense):
            cell.to_float(mstype.float32)


def set_context(args, config):

    if args.platform == "GPU":
        context.set_context(mode=context.GRAPH_MODE,
                        device_target="GPU",
                        save_graphs=False)
        context.set_auto_parallel_context(device_num=config.device_num,
                        parallel_mode=ParallelMode.DATA_PARALLEL,mirror_mean=True)
    
    elif args.platform == "CPU":
        context.set_context(mode=context.GRAPH_MODE,
                        device_target="CPU",
                        save_graphs=False)

    elif args.platform == "Ascend":
        context.set_context(mode=context.GRAPH_MODE,
                        device_target="Ascend", 
                        device_id=config.device_id, save_graphs=True)
        if config.run_distribute:
            context.set_auto_parallel_context(device_num=config.rank_size, parallel_mode=ParallelMode.DATA_PARALLEL,
                                                parameter_broadcast=True, mirror_mean=True)
            # auto_parallel_context().set_all_reduce_fusion_split_indices([140])
    else:
        raise ValueError("Unsupport platform.")

def config_ckpoint(args_opt, config, lr, step_size):
    cb = None
    if args_opt.platform in ("CPU", "GPU") or config.rank_id == 0:
        cb = [Monitor(lr_init=lr.asnumpy())]
    
        if args_opt.save_checkpoint:
            config_ck = CheckpointConfig(save_checkpoint_steps=args_opt.save_checkpoint_epochs * step_size,
                                    keep_checkpoint_max=args_opt.keep_checkpoint_max)
            ckpt_save_dir = args_opt.save_checkpoint_path

            #TODO CPU Multi CORE
                # if args_opt.platform in ("CPU", "GPU"):
                    # ckpt_save_dir += "ckpt_" + str(get_rank()) + "/"

            if args_opt.platform == "GPU":
                ckpt_save_dir += "ckpt_" + str(get_rank()) + "/"

            ckpt_cb = ModelCheckpoint(prefix="mobilenetV2", directory=ckpt_save_dir, config=config_ck)
            cb += [ckpt_cb]

    return cb


def init_device(config):

    if (config.platform == "Ascend" and config.run_distribute) or (config.platform == "GPU"):
        init(config.ccl)
    else:
        pass