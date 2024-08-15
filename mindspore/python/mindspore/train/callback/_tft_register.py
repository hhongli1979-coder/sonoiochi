# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# htft://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Checkpoint related classes and functions."""

import os
import sys
import copy
from mindspore.train.serialization import save_checkpoint, _convert_cell_param_and_names_to_dict, _get_merged_param_data
from mindspore.parallel._auto_parallel_context import _get_auto_parallel_context
from mindspore.parallel._utils import _get_device_num
from mindspore import _checkparam as Validator
from mindspore.train.callback._callback import Callback
from mindspore.common.tensor import Tensor
from mindspore import context
import mindspore as ms
from mindspore.communication import get_rank
from mindspore.parallel.checkpoint_transform import sync_pipeline_shared_parameters

from mindspore.train._utils import get_parameter_redundancy
from mindspore import log as logger
from mindspore.parallel._utils import _is_in_auto_parallel_mode
from mindspore.common.api import _get_parameter_layout
from mindspore.utils import send_recv


def _get_dp_from_layout(parameter_layout_dict):
    """ Get dp and tp from layout dict. """
    pp_num = _get_auto_parallel_context("pipeline_stages")
    dev_num = _get_device_num()
    global_rank = get_rank()
    pipe_size = dev_num // pp_num
    initial_rank = (global_rank // pipe_size) * pipe_size
    parameter_redundancy_dict = get_parameter_redundancy(
        parameter_layout_dict, initial_rank)
    value_len = sys.maxsize
    min_value = ()
    for key, value in parameter_redundancy_dict.items():
        if "accu_grads" in key or "inputs" in key:
            continue
        for item in value:
            if len(item) < value_len and global_rank in item:
                value_len = len(item)
                min_value = item
    return min_value


def _get_ckpt_dir(step, ckpt_save_path, is_tmp_file):
    """ Common func to generate ckpt dir name."""
    tmp = "_tmp" if is_tmp_file else ""
    mid_dir = f"tft_saved_checkpoints-step_{str(step)}{tmp}"
    return os.path.join(ckpt_save_path, mid_dir)


def _flush_from_cache(cb_params):
    """ Flush cache data to host if tensor is cache enable."""
    params = cb_params.train_network.get_parameters()
    for param in params:
        if param.cache_enable:
            Tensor(param).flush_from_cache()

def _convert_net_to_param_list(save_obj):
    """Convert nn.Cell to param_list."""
    sync_pipeline_shared_parameters(save_obj)
    param_list = []
    parameter_layout_dict = save_obj.parameter_layout_dict
    if _is_in_auto_parallel_mode() and not parameter_layout_dict:
        parameter_layout_dict = _get_parameter_layout()
    if not _is_in_auto_parallel_mode():
        save_obj.init_parameters_data()
    param_dict = _convert_cell_param_and_names_to_dict(save_obj, None)
    for (key, value) in param_dict.items():
        each_param = {"name": key}
        param_data = Tensor(value.asnumpy())
        # in automatic model parallel scenario, some parameters were split to all the devices,
        # which should be combined before saving
        if key in parameter_layout_dict:
            param_data = _get_merged_param_data(
                save_obj, parameter_layout_dict, key, param_data, False)
        each_param["data"] = param_data
        param_list.append(each_param)
    return param_list

def _save_checkpoint_on_failure(step, save_info, args, cb_ctx):
    """ Callback used for TFT save ckpt function when errors occur."""
    logger.info("Enter _save_checkpoint_on_failure function")
    ckpt_save_path = cb_ctx._ckpt_save_path
    cb_params = args
    cur_rank = get_rank()
    append_dict = {}
    append_dict["cur_epoch_num"] = cb_params.cur_epoch_num
    append_dict["cur_step_num"] = int((cb_params.cur_step_num - 1) % cb_params.batch_num + 1)
    append_dict["cur_rank"] = cur_rank
    append_dict["batch_num"] = cb_params.batch_num
    append_dict["global_step"] = cb_params.cur_step_num

    _flush_from_cache(cb_params)
    logger.info("flush params to cache success.")
    save_params = _convert_net_to_param_list(cb_params.train_network)
    logger.info("Convert to params list success.")
    save_params_copy = copy.deepcopy(save_params)
    logger.info("Deep Copy params success.")

    ckpt_file = f"iteration-{str(append_dict['cur_epoch_num'])}_{str(append_dict['cur_step_num'])}.ckpt"
    cur_ckpt_dir = _get_ckpt_dir(step, ckpt_save_path, True) + "/rank_" + str(cur_rank)
    os.makedirs(cur_ckpt_dir)
    cur_file = os.path.join(cur_ckpt_dir, ckpt_file)
    save_checkpoint(save_params_copy, cur_file,
                    integrated_save=False, append_dict=append_dict)
    logger.info("Finish _save_checkpoint_on_failure function")

def _rename_save_result(step, cb_ctx):
    """ Callback used for TFT rename function after ckpt save callback was finished and successful."""
    logger.info("Enter _rename_save_result function")
    tmp_dir = _get_ckpt_dir(step, cb_ctx._ckpt_save_path, True)
    fin_dir = _get_ckpt_dir(step, cb_ctx._ckpt_save_path, False)

    os.rename(tmp_dir, fin_dir)
    logger.info("Finish _rename_save_result function")


def _tft_repair_callback(step, need_rebuild, error_ranks, repair_info, args, context):
    if(repair_info["repair_type"] == tft.RepairType.RT_UCE_HIGHLEVEL or repair_info["repair_type"] == tft.RepairType.RT_UCE_LOWLEVEL):
        cur_rank = get_rank()
        repair_device(cur_rank)

    cb_params = args[0]
    src_rank = repair_info["src"]
    dst_rank = repair_info["dst"]
    send_recv(cb_params.network.trainable_params(), src_rank, dst_rank)

def _tft_clean_callback(context):
    cur_rank = get_rank()
    clean_device(cur_rank)

    

def _tft_stop_callback(context):
    cur_rank = get_rank()
    stop_device(cur_rank)


class TFTRegister(Callback):
    """
    This callback is used to enable the feature
    `MindIO TFT <htfts://www.hiascend.com/document/detail/zh/mindx-dl/60rc1/mindio/mindiotft/mindiotft001.html>`_.
    This callback will execute TFT operations during training process, such as TFT init, report and exception handle.

    Note:
        Required for Ascend GE LazyInline mode only. And pipline size must be greater than 1.

    Args:
        controller_ip (str): TFT controller's ip address, used for init TFT controller.
        controller_port (int): TFT controller's ip port, used for init TFT controller and processor.
        ckpt_save_path (str): Checkpoint save directory when failure occurs, checkpoint file will save to directory
           named tft_saved_checkpoints-{cur_epoch_num}_{cur_step_num} under this directory.

    Raises:
        Exception: TFT init failed.
        ModuleNotFoundError: Mindio TFT whl package is not installed.

    Examples:
        >>> import numpy as np
        >>> import os
        >>> import math
        >>> import mindspore as ms
        >>> import mindspore.dataset as ds
        >>> from mindspore import nn, ops, Parameter, train
        >>> from mindspore.communication import init
        >>> from mindspore.common.initializer import initializer, HeUniform
        >>> from mindspore.train import Model, TFTRegister
        >>> from mindspore import dataset as ds
        >>> ms.set_context(mode=ms.GRAPH_MODE, jit_level='O2')
        >>> ms.set_auto_parallel_context(parallel_mode=ms.ParallelMode.SEMI_AUTO_PARALLEL, pipeline_stages=2)
        >>> init()
        >>> ms.set_seed(1)
        >>> ms.set_auto_parallel_context(strategy_ckpt_config={"save_file":
        >>>                             "./src_pipeline_strategys/src_strategy_{}.ckpt".format(get_rank())})
        >>> class MatMulCell(nn.Cell):
        ...     def __init__(self, param=None, shape=None):
        ...         super().__init__()
        ...         if shape is None:
        ...             shape = [28 * 28, 512]
        ...         weight_init = HeUniform(math.sqrt(5))
        ...         self.param = Parameter(initializer(weight_init, shape), name="param")
        ...         if param is not None:
        ...             self.param = param
        ...         self.print = ops.Print()
        ...         self.matmul = ops.MatMul()
        ...
        ...     def construct(self, x):
        ...         out = self.matmul(x, self.param)
        ...         self.print("out is:", out)
        ...         return out
        >>>
        >>> class Network(nn.Cell):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.flatten = nn.Flatten()
        ...         self.layer1 = MatMulCell()
        ...         self.relu1 = nn.ReLU()
        ...         self.layer2 = nn.Dense(512, 512)
        ...         self.relu2 = nn.ReLU()
        ...         self.layer3 = nn.Dense(512, 10)
        ...
        ...     def construct(self, x):
        ...         x = self.flatten(x)
        ...         x = self.layer1(x)
        ...         x = self.relu1(x)
        ...         x = self.layer2(x)
        ...         x = self.relu2(x)
        ...         logits = self.layer3(x)
        ...         return logits
        >>>
        >>> net = Network()
        >>> net.layer1.pipeline_stage = 0
        >>> net.relu1.pipeline_stage = 0
        >>> net.layer2.pipeline_stage = 0
        >>> net.relu2.pipeline_stage = 1
        >>> net.layer3.pipeline_stage = 1
        >>>
        >>> def create_dataset(batch_size):
        ...     dataset_path = os.getenv("DATA_PATH")
        ...     dataset = ds.MnistDataset(dataset_path)
        ...     image_transforms = [
        ...         ds.vision.Rescale(1.0 / 255.0, 0),
        ...         ds.vision.Normalize(mean=(0.1307,), std=(0.3081,)),
        ...         ds.vision.HWC2CHW()
        ...     ]
        ...     label_transform = ds.transforms.TypeCast(ms.int32)
        ...     dataset = dataset.map(image_transforms, 'image')
        ...     dataset = dataset.map(label_transform, 'label')
        ...     dataset = dataset.batch(batch_size)
        ...     return dataset
        >>>
        >>> data_set = create_dataset(32)
        >>>
        >>> optimizer = nn.SGD(net.trainable_params(), 1e-2)
        >>> loss_fn = nn.CrossEntropyLoss()
        >>>
        >>> net_with_loss = nn.PipelineCell(nn.WithLossCell(net, loss_fn), 4)
        >>> net_with_loss.set_train()
        >>> model = Model(net_with_loss, optimizer=optimizer)
        >>> tft_cb = TFTRegister("192.168.0.1", 2000, "./tft_checkpoint/")
        >>> loss_cb = train.LossMonitor(1)
        >>> model.train(1, dataset, callbacks=[tft_cb, loss_cb])
    """

    def __init__(self, ctrl_rank_id, ctrl_ip, ctrl_port, ckpt_save_path):
        super(TFTRegister, self).__init__()
        # let it raises errors if not install mindio_tft package
        from mindio_ttp import framework_ttp as tft
        self.tft = tft
        Validator.check_non_negative_int(ctrl_port)
        self.has_init_replica = False
        self.enable = False
        mode = context.get_context("mode")
        if context.get_context("device_target") != "Ascend" or mode != context.GRAPH_MODE:
            logger.warning(
                "MindIO adataper only support on Ascend device with GRAPH Mode.")
            return
        tft_env = os.getenv("MS_ENABLE_TFT")
        if ("TTP:1" not in tft_env) and ("UCE:1" not in tft_env):
            logger.warning("MindIO adataper need custom switch on.")
            return
        self.enable = True
        self._controller_ip = ctrl_ip
        self._controller_rank_id = ctrl_rank_id
        self._controller_port = ctrl_port
        self._ckpt_save_path = ckpt_save_path
        self._init_tft()

    def _set_tft_optimizer_replica(self, run_context):
        """ set Mindio TFT optimizer replica info, used internal. """
        cur_rank = get_rank()
        cb_params = run_context.original_args()
        param_layout_dict = cb_params.train_network.parameter_layout_dict
        dp = _get_dp_from_layout(param_layout_dict)
        logger.info(f"Set TFT replica with dp: {dp}.")
        replica_info = [
            {
                "type": self.tft.OpType.Attention, 
                "rank_list": dp, 
                "replica_cnt": len(dp), 
                "replica_shift":-1
            }
        ]
        self.tft.tft_set_optimizer_replica(cur_rank, replica_info)

    def _init_tft(self):
        """ Init Mindio TFT, used internal. """
        logger.info("Begin to init tft.")
        self.tft.tft_register_save_ckpt_handler(_save_checkpoint_on_failure, self)
        self.tft.tft_register_rename_handler(_rename_save_result, self)
        self.tft.tft_register_stop_handler(_tft_stop_callback, self)
        self.tft.tft_register_clean_handler(_tft_clean_callback, self)
        self.tft.tct_register_repair_handler(_tft_repair_callback, self)

        world_size = _get_device_num()
        cur_rank = get_rank()
        enable_local_copy = False
        enable_arf = False
        enable_zit = False
        enable_tls = False
        tls_key_dir = None

        if cur_rank == self._controller_rank_id:
            logger.info(f"Begin to start tft controller on rank_id:{cur_rank}")
            self.tft.tft_init_controller(cur_rank, world_size, enable_local_copy, enable_arf, enable_zit)
            self.tft.tft_start_controller(self._controller_ip, self._controller_port, enable_tls, tls_key_dir)
            logger.info("Finish start tft controller.")

        logger.info("Begin to start tft processor.")
        self.tft.tft_init_processor(cur_rank, world_size, enable_local_copy, enable_tls, tls_key_dir)
        self.tft.tft_start_processor(self._controller_ip, self._controller_port)
        logger.info("Finished start tft processor.")

    def on_train_step_end(self, run_context):
        """
        Init TFT Controller only once after first step finished.
        And report status to MindIO TFT after every step finished.

        Args:
            run_context (RunContext): Context of the train running. Refer to
                                      :class:`mindspore.train.RunContext` for detail.

        """
        if self.enable is False:
            return
        if self.has_init_replica is False:
            self.has_init_replica = True
            self._set_tft_optimizer_replica(run_context)
        logger.info("Set optimizer finish step status to TFT.")
        cb_params = run_context.original_args()
        self.tft.tft_end_updating_os(cb_params.cur_step_num)

    def on_train_begin(self, run_context):
        cb_params = run_context.original_args()
        logger.info("Set set args to TFT.")
        self.tft.tft_set_step_args(cb_params)

    def end(self, run_context):
        cur_rank = get_rank()
        if cur_rank == self._controller_rank_id:
            self.tft.destroy_controller()
        self.tft.destroy_processor()

    @staticmethod
    def load_checkpoint_with_backup(ckpt_file_path, strategy_file_path, net):
        """
        Load checkpoint into network, and use strategy file to find backup checkpoint file
        when origin checkpoint file not found.

        Note:
           This API must be called after the communication is initialized because the cluster information
           needs to be obtained internally.

        Args:
            ckpt_file_path (str): the checkpoint file to be loaded.
            strategy_file_path (str): strategy file path for current rank.
            net (Cell): network that needs to load checkpoint.

        Returns:
            Dict, checkpoint weights after loaded.

        Raises:
            ValueError: Failed to load the checkpoint file.

        Examples:
            >>> import numpy as np
            >>> from mindspore import nn
            >>> from mindspore.train import Model, TFTRegister
            >>> from mindspore import dataset as ds
            >>> ms.set_context(mode=ms.GRAPH_MODE)
            >>> ms.set_auto_parallel_context(parallel_mode=ms.ParallelMode.DATA_PARALLEL, gradients_mean=True)
            >>> init()
            >>> ms.set_seed(1)
            >>> class Network(nn.Cell):
            ...     def __init__(self):
            ...         super().__init__()
            ...         self.flatten = nn.Flatten()
            ...         self.fc = nn.Dense(28*28, 10, weight_init="normal", bias_init="zeros")
            ...         self.relu = nn.ReLU()
            ...
            ...     def construct(self, x):
            ...         x = self.flatten(x)
            ...         logits = self.relu(self.fc(x))
            ...         return logits
            >>>
            >>> net = Network()
            >>>
            >>> def create_dataset(batch_size):
            ...     dataset_path = os.getenv("DATA_PATH")
            ...     rank_id = get_rank()
            ...     rank_size = get_group_size()
            ...     dataset = ds.MnistDataset(dataset_path, num_shards=rank_size, shard_id=rank_id)
            ...     image_transforms = [
            ...         ds.vision.Rescale(1.0 / 255.0, 0),
            ...         ds.vision.Normalize(mean=(0.1307,), std=(0.3081,)),
            ...         ds.vision.HWC2CHW()
            ...     ]
            ...     label_transform = ds.transforms.TypeCast(ms.int32)
            ...     dataset = dataset.map(image_transforms, 'image')
            ...     dataset = dataset.map(label_transform, 'label')
            ...     dataset = dataset.batch(batch_size)
            ...     return dataset
            >>> data_set = create_dataset(32)
            >>> ckpt_file= "./rank_5/iteration-1_40.ckpt"
            >>> strategy_file = "./src_pipeline_strategys/src_strategy_5.ckpt"
            >>> param_dict = TFTRegister.load_checkpoint_with_backup(ckpt_file, stragegy_file, net)
            >>> data_set.set_init_step(param_dict["global_step"])
        """
        logger.info("Start load checkpoint with strategy file.")
        try:
            param_dict = ms.load_checkpoint(ckpt_file_path)
        except ValueError as e:
            logger.warning(
                "Loading origin checkpoint file failed, the reason is:{}.".format(str(e)))
            dp = _get_dp_from_layout(strategy_file_path)
            rank = get_rank()
            logger.info(
                "Can't load origin checkpoint file, found dp:{}.".format(dp))
            for i in dp:
                if i == rank:
                    continue
                new_ckpt = ckpt_file_path.replace(
                    f"/rank_{rank}/", f"/rank_{str(i)}/")
                if not os.path.isfile(new_ckpt):
                    continue
                try:
                    param_dict = ms.load_checkpoint(new_ckpt)
                except ValueError as e1:
                    logger.warning(
                        "Loading strategy checkpoint file failed, the reason is:{}.".format(str(e1)))
                    param_dict = None
        if param_dict:
            logger.info("Found param dict, load it into network.")
            ms.load_param_into_net(net, param_dict)
        else:
            raise ValueError(
                "Load checkpoint file failed, please check your config is set correctly.")
        logger.info("Finish load checkpoint with strategy file.")
        return param_dict
