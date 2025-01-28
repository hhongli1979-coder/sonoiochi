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
"""Cell of auto parallel"""
import os
import mindspore as ms
import numpy as np
from mindspore import context
from mindspore.common.tensor import Tensor
from mindspore.nn.cell import Cell
from mindspore.common.api import jit
from mindspore.communication.management import get_rank, get_group_size
from mindspore.context import PYNATIVE_MODE, LAX, RELEASE


class AutoParallel(Cell):
    """
    AutoParallel Cell
    TODO: 1, check; 2, comment
    """

    def __init__(self, network, parallel_mode="semi_auto"):
        super(AutoParallel, self).__init__()
        self.network = network

        self._parallel_mode = parallel_mode

        # TODO support single device
        self._global_rank = get_rank()  # global_rank  
        self._device_num = get_group_size()  # device_num

        self._load_strategy_file_path = ""  # strategy_ckpt_config
        self._save_strategy_file_path = ""  # strategy_ckpt_config
        self._only_trainable_params = True  # strategy_ckpt_config

        self._dataset_strategy = "data_parallel"
        self._dataset_strategy_config = "data_parallel"  # dataset_strategy config
        self._full_batch = False  # full_batch

        self._enable_parallel_optimizer = False  # parallel_optimizer_config
        self._optimizer_weight_shard_size = -1  # parallel_optimizer_config
        self._parallel_optimizer_threshold = -1  # parallel_optimizer_config
        self._gradient_accumulation_shard = False  # parallel_optimizer_config

        self._pipeline_stages = 1  # pipeline_stages
        self._pipeline_result_broadcast = False  # pipeline_result_broadcast
        self._pipeline_interleave = False  # pipeline_config
        self._pipeline_scheduler = "1f1b"  # pipeline_config

        self._comm_fusion_config = dict()  # comm_fusion
        self._force_fp32_communication = False  # force_fp32_communication
        self._enable_alltoall = False  # enable_alltoall
        self._parameter_broadcast = False  # parameter_broadcast
        self._group_ckpt_save_file = ""  # group_ckpt_save_file
        self._dump_local_norm = False  # dump_local_norm
        self._gradients_mean = False  # gradients_mean
        self._gradient_fp32_sync = True  # gradient_fp32_sync
        self._loss_repeated_mean = True  # loss_repeated_mean

        self._memory_offload_config = dict()  # context.set_offload_context
        self._transformer_opt_config = ""  # ascend_config

        # TODO: ascend_config_context
        self._device_id = 0  # mindspore.set_device
        self._device_target = ""  # mindspore.set_device

        self._max_device_memory = " 1024GB"  # mindspore.runtime.set_memory
        self._variable_memory_max_size = ""  # mindspore.runtime.set_memory
        self._mempool_block_size = "1GB"  # mindspore.runtime.set_memory

        self._op_timeout = 900  # mindspore.device_context.ascend.op_debug.execute_timeout

        self._save_graphs = 0  # MS_DEV_SAVE_GRAPHS
        self._save_graphs_path = "."  # MS_DEV_SAVE_GRAPHS

        self._deterministic = 'OFF'  # mindspore.set_deterministic

        self._print_file_path = "."
        self._env_config_path = "."

        self._precompile_only = False  # MS_DEV_PRECOMPILE_ONLY
        self._reserve_class_name_in_scope = True
        self._pynative_synchronize = False  # mindspore.runtime.launch_blocking
        self._mode = PYNATIVE_MODE

        self._enable_graph_kernel = False
        self._graph_kernel_flags = ""  # MS_DEV_GRAPH_KERNEL_FLAGS
        self._enable_reduce_precision = True

        self._aoe_tune_mode = "online"  # mindspore.device_context.ascend.op_tuning.aoe_tune_mode
        self._aoe_config = ""  # mindspore.device_context.ascend.op_tuning.aoe_job_type

        self._check_bprop = False
        self._max_call_depth = 1000  # mindspore.set_recursion_limit
        self._grad_for_scalar = False

        self._enable_compile_cache = False  # MS_COMPILER_CACHE_ENABLE
        self._compile_cache_path = "."
        self._inter_op_parallel_num = 0
        self._runtime_num_threads = 30
        self._disable_format_transform = False
        self._support_binary = False
        self._memory_optimize_level = "O0"
        self._memory_offload = 'OFF'  # TODO

        self._ascend_config = {}
        self._jit_syntax_level = LAX
        self._debug_level = RELEASE
        self._gpu_config = {}
        self._jit_config = {}
        self._exec_order = "bfs"

    def load_strategy_file(self, file_path, only_trainable_params=True):
        if not isinstance(file_path, str):
            raise TypeError("the argument 'file_path' must be str, but got the type : {} .".format(type(file_path)))
        if not isinstance(only_trainable_params, bool):
            raise TypeError("the argument 'only_trainable_params' must be bool, but got the type : {} .".format(
                type(only_trainable_params)))
        self._load_strategy_file_path = file_path
        self._only_trainable_params = only_trainable_params

    def save_strategy_file(self, file_path, only_trainable_params=True):
        if not isinstance(file_path, str):
            raise TypeError("the argument 'file_path' must be str, but got the type : {} .".format(type(file_path)))
        if not isinstance(only_trainable_params, bool):
            raise TypeError("the argument 'only_trainable_params' must be bool, but got the type : {} .".format(
                type(only_trainable_params)))
        dir_path = os.path.dirname(file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, mode=0o700, exist_ok=True)
        self._save_strategy_file_path = file_path
        self._only_trainable_params = only_trainable_params

    def set_dataset_strategy(self, config):
        """
        Set dataset sharding strategy.

        Args:
            config (str or tuple(tuple)): The dataset sharding strategy.
        """
        self._dataset_strategy_config = config
        self.check_dataset_strategy_config()
        if isinstance(config, str):
            if config not in ("full_batch", "data_parallel"):
                raise ValueError("For 'AutoParallel.dataset_strategy', the argument "
                                 "'config' must be 'full_batch' or 'data_parallel', but got the value : {}."
                                 .format(config))
            self._dataset_strategy = config
            self._full_batch = (config == "full_batch")
            return
        if isinstance(config, np.ndarray):
            config = tuple(config)
        if not isinstance(config, tuple):
            raise TypeError("For 'AutoParallel.dataset_strategy', the argument 'config' "
                            "must be str or tuple type, but got the type : {}.".format(type(config)))
        for ele in config:
            if isinstance(ele, np.ndarray):
                ele = tuple(ele)
            if not isinstance(ele, tuple):
                raise TypeError("For 'AutoParallel.dataset_strategy', the element of argument "
                                "'config' must be tuple, but got the type : {} .".format(type(ele)))
            for dim in ele:
                if not isinstance(dim, int):
                    raise TypeError("For 'AutoParallel.dataset_strategy', the element of argument "
                                    "'config' must be int type, but got the type : {} .".format(type(dim)))
        if context.get_context('mode') == context.PYNATIVE_MODE:
            raise ValueError("In PyNative mode, the setting value of 'config' must be either 'full_batch' "
                             f"or 'data_parallel', but got {config}.")
        self._dataset_strategy = config

    def check_dataset_strategy_config(self):
        """
        Check dataset_strategy_config.

        Raises:
            ValueError: If the dataset_strategy_config is none.
        """
        if self._dataset_strategy_config is None:
            raise ValueError("dataset_strategy is none in config!!!")

    @property
    def dataset_strategy(self):
        return self._dataset_strategy

    def hsdp(self, optimizer_weight_shard_size=-1, parallel_optimizer_threshold=64, gradient_accumulation_shard=False):
        self._enable_parallel_optimizer = True
        self._optimizer_weight_shard_size = optimizer_weight_shard_size
        self._parallel_optimizer_threshold = parallel_optimizer_threshold
        self._gradient_accumulation_shard = gradient_accumulation_shard

    def pipeline(self, pipeline_stages=1, pipeline_result_broadcast=False, pipeline_interleave=False,
                 pipeline_scheduler="1f1b"):
        self._pipeline_stages = pipeline_stages
        self._pipeline_result_broadcast = pipeline_result_broadcast
        self._pipeline_interleave = pipeline_interleave
        self._pipeline_scheduler = pipeline_scheduler

    def comm_fusion(self, config):
        self._comm_fusion_config = config

    @property
    def parallel_mode(self):
        return self._parallel_mode

    @parallel_mode.setter
    def parallel_mode(self, value):
        self._parallel_mode = value

    @property
    def full_batch(self):
        return self._full_batch

    @full_batch.setter
    def full_batch(self, value):
        self._full_batch = value

    @property
    def force_fp32_communication(self):
        return self._force_fp32_communication

    @force_fp32_communication.setter
    def force_fp32_communication(self, flag):
        self._force_fp32_communication = flag

    @property
    def enable_alltoall(self):
        return self._enable_alltoall

    @enable_alltoall.setter
    def enable_alltoall(self, flag):
        self._enable_alltoall = flag

    @property
    def parameter_broadcast(self):
        return self._parameter_broadcast

    @parameter_broadcast.setter
    def parameter_broadcast(self, flag):
        self._parameter_broadcast = flag

    @property
    def group_ckpt_save_file(self):
        return self._group_ckpt_save_file

    @group_ckpt_save_file.setter
    def group_ckpt_save_file(self, file_path):
        self._group_ckpt_save_file = file_path

    @property
    def dump_local_norm(self):
        return self._dump_local_norm

    @dump_local_norm.setter
    def dump_local_norm(self, flag):
        self._dump_local_norm = flag

    @property
    def gradients_mean(self):
        return self._gradients_mean

    @gradients_mean.setter
    def gradients_mean(self, flag):
        self._gradients_mean = flag

    @property
    def gradient_fp32_sync(self):
        return self._gradient_fp32_sync

    @gradient_fp32_sync.setter
    def gradient_fp32_sync(self, flag):
        self._gradient_fp32_sync = flag

    @property
    def loss_repeated_mean(self):
        return self._loss_repeated_mean

    @loss_repeated_mean.setter
    def loss_repeated_mean(self, flag):
        self._loss_repeated_mean = flag

    def transformer_opt(self, file_path):
        self._transformer_opt_config = file_path

    def auto_memory_offload(self, config):
        self._memory_offload_config = config

    @jit()  # TODO: add the parallel flag for jit
    def construct(self, *inputs):
        return self.network(*inputs)
