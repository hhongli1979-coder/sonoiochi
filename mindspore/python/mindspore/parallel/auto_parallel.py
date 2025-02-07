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
        super(AutoParallel, self).__init__(auto_prefix=False)
        self.network = network

        self._parallel_mode = parallel_mode

        self._global_rank = get_rank() # global_rank  
        self._device_num = get_group_size()  # device_num

        self._load_strategy_file_path = ""  # strategy_ckpt_config
        self._save_strategy_file_path = ""  # strategy_ckpt_config
        self._only_trainable_params = True  # strategy_ckpt_config
 
        self._dataset_strategy_config = "data_parallel" # dataset_strategy config 
        self._full_batch = False # full_batch
 
        self._enable_parallel_optimizer = False  # parallel_optimizer_config
        self._optimizer_weight_shard_size = -1  # parallel_optimizer_config
        self._parallel_optimizer_threshold = -1  # parallel_optimizer_config
        self._gradient_accumulation_shard = False  # parallel_optimizer_config
 
        self._pipeline_stages = 1  # pipeline_stages
        self._pipeline_result_broadcast = False  # pipeline_result_broadcast
        self._pipeline_interleave = False  # pipeline_config
        self._pipeline_scheduler = "1f1b"  # pipeline_config
 
        self._comm_fusion_config = dict()  # comm_fusion

        self._force_fp32_communication = False # force_fp32_communication
        self._enable_alltoall = False  # enable_alltoall
        self._parameter_broadcast = False # parameter_broadcast
        self._group_ckpt_save_file = ""  # group_ckpt_save_file
        self._dump_local_norm = False  # dump_local_norm
        self._gradients_mean = False  # gradients_mean
        self._gradient_fp32_sync = True  # gradient_fp32_sync
        self._loss_repeated_mean = True  # loss_repeated_mean
 
        self._memory_offload_config = dict()  # context.set_offload_context
        self._transformer_opt_config = ""  # ascend_config, parallel_speed_up_json_path

 
    def get_parallel_mode(self):
        return self._parallel_mode

    def load_strategy_file(self, file_path, only_trainable_params=True):
        if not isinstance(file_path, str):
            raise TypeError("the argument 'file_path' must be str, but got the type : {} .".format(type(file_path)))
        if not isinstance(only_trainable_params, bool):
            raise TypeError("the argument 'only_trainable_params' must be bool, but got the type : {} .".format(type(only_trainable_params)))
        self._load_strategy_file_path = file_path
        self._only_trainable_params = only_trainable_params
    
    def get_load_strategy_file(self):
        return self._load_strategy_file_path
 
    def save_strategy_file(self, file_path, only_trainable_params=True):
        if not isinstance(file_path, str):
            raise TypeError("the argument 'file_path' must be str, but got the type : {} .".format(type(file_path)))
        if not isinstance(only_trainable_params, bool):
            raise TypeError("the argument 'only_trainable_params' must be bool, but got the type : {} .".format(type(only_trainable_params)))
        dir_path = os.path.dirname(file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, mode=0o700, exist_ok=True)
        self._save_strategy_file_path = file_path
        self._only_trainable_params = only_trainable_params

    def get_save_strategy_file(self):
        return self._save_strategy_file_path

    def dataset_strategy(self, config):
        """
        Set dataset sharding strategy.

        Args:
            config (str or tuple(tuple)): The dataset sharding strategy.
        """
        if config is None:
            raise ValueError("dataset_strategy is none in config!!!")

        if isinstance(config, str):
            if config not in ("full_batch", "data_parallel"):
                raise ValueError("For 'AutoParallel.dataset_strategy', the argument "
                                 "'config' must be 'full_batch' or 'data_parallel', but got the value : {}."
                                 .format(config))
            self._full_batch = (config == "full_batch")
            self._dataset_strategy_config = config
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
        self._dataset_strategy_config = config
            
    def get_dataset_strategy(self):
        return self._dataset_strategy_config
    
    def hsdp(self, shard_size=-1, threshold=-1, gradient_accumulation_shard=False):
        self._enable_parallel_optimizer = True
        self._optimizer_weight_shard_size = shard_size
        self._parallel_optimizer_threshold = threshold
        self._gradient_accumulation_shard = gradient_accumulation_shard
    
    def get_hsdp(self):
        return {
            "hsdp_is_set" : self._enable_parallel_optimizer,
            "shard_size" : self._optimizer_weight_shard_size,
            "threshold" : self._parallel_optimizer_threshold,
            "gradient_accumulation_shard" : self._gradient_accumulation_shard
        }
        
    def pipeline(self, pipeline_stages=1, pipeline_result_broadcast=False, pipeline_interleave=False,
                 pipeline_scheduler="1f1b"):
        self._pipeline_stages = pipeline_stages
        self._pipeline_result_broadcast = pipeline_result_broadcast
        self._pipeline_interleave = pipeline_interleave
        self._pipeline_scheduler = pipeline_scheduler

    def get_pipeline(self):
        return {
            "pipeline_stages" : self._pipeline_stages,
            "pipeline_result_broadcast" : self._pipeline_result_broadcast,
            "pipeline_interleave" : self._pipeline_interleave,
            "pipeline_scheduler" : self._pipeline_scheduler
        }

    def comm_fusion(self, config):
        self._comm_fusion_config = config

    def get_comm_fusion(self):
        return self._comm_fusion_config

    def set_force_fp32_communication(self, flag):
        self._force_fp32_communication = flag

    def get_force_fp32_communication(self):
        return self._force_fp32_communication

    def set_alltoall(self, flag):
        self._enable_alltoall = flag

    def get_alltoall(self):
        return self._enable_alltoall

    def set_parameter_broadcast(self, flag):
        self._parameter_broadcast = flag

    def get_parameter_broadcast(self):
        return self._parameter_broadcast

    def set_group_ckpt_save_file(self, file_path):
        self._group_ckpt_save_file = file_path

    def get_group_ckpt_save_file(self):
        return self._group_ckpt_save_file

    def set_dump_local_norm(self, flag):
        self._dump_local_norm = flag

    def get_dump_local_norm(self):
        return self._dump_local_norm

    def set_gradients_mean(self, flag):
        self._gradients_mean = flag

    def get_gradients_mean(self):
        return self._gradients_mean

    def set_gradient_fp32_sync(self, flag):
        self._gradient_fp32_sync = flag

    def get_gradient_fp32_sync(self):
        return self._gradient_fp32_sync

    def set_loss_repeated_mean(self, flag):
        self._loss_repeated_mean = flag

    def get_loss_repeated_mean(self):
        return self._loss_repeated_mean
    
    def transformer_opt(self, file_path):
        self._transformer_opt_config = file_path
 
    def auto_memory_offload(self, config):
        self._memory_offload_config = config
 
    @jit() # TODO: add the parallel flag for jit
    def construct(self, *inputs):
        return self.network(*inputs)
 
         
    
