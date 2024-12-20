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
import numpy as np
from mindspore import Tensor, context
from mindspore.nn.cell import Cell
from mindspore.common.api import jit 
from mindspore.communication.management import get_rank, get_group_size
 
class AutoParallel(Cell):
    """
    AutoParallel Cell
    TODO: 1, check; 2, comment
    """
    def __init__(self, network, search_mode="sharding_propagation"):
        super(AutoParallel, self).__init__()
        self.network = network
 
        self._parallel_mode = "auto_parallel"  # parallel_mode
        self._global_rank = get_rank() # global_rank
        self._device_num = get_group_size()  # device_num
        self.search_mode = search_mode  # search_mode
 
        self.load_strategy_file_path = ""  # strategy_ckpt_config
        self.save_strategy_file_path = ""  # strategy_ckpt_config
        self.only_trainable_params = True  # strategy_ckpt_config
 
        self.dataset_strategy_config = None  # dataset_strategy config
        self._dataset_strategy = None # dataset_strategy
        self._full_batch = False # full_batch
 
        self._enable_parallel_optimizer = False  # parallel_optimizer_config
        self.optimizer_weight_shard_size = -1  # parallel_optimizer_config
        self.parallel_optimizer_threshold = 64  # parallel_optimizer_config
        self.gradient_accumulation_shard = False  # parallel_optimizer_config
 
        self.pipeline_stages = 1  # pipeline_stages
        self.pipeline_result_broadcast = False  # pipeline_result_broadcast
        self.pipeline_interleave = False  # pipeline_config
        self.pipeline_scheduler = ""  # pipeline_config
        self._pipeline_stage_split_num = 1 # stage_num
 
        self.comm_fusion_config = dict()  # comm_fusion
 
        self.force_fp32_communication = False # force_fp32_communication
        self.enable_alltoall = False  # enable_alltoall
        self._parameter_broadcast = False # parameter_broadcast
        self.group_ckpt_save_file = ""  # group_ckpt_save_file
        self.dump_local_norm = False  # dump_local_norm
        self._gradients_mean = False  # gradients_mean
        self._gradient_fp32_sync = False  # gradient_fp32_sync
        self._loss_repeated_mean = False  # loss_repeated_mean
 
        self.memory_offload_config = dict()  # context.set_offload_context
        self.transformer_opt_config = ""  # ascend_config
 
    def load_strategy_file(self, file_path, only_trainable_params=True):
        self.load_strategy_file_path = file_path
        self.only_trainable_params = only_trainable_params
 
    def save_strategy_file(self, file_path, only_trainable_params=True):
        self.save_strategy_file_path = file_path
        self.only_trainable_params = only_trainable_params
 
    def set_dataset_strategy(self, config):
        """
        Set dataset sharding strategy.

        Args:
            config (str or tuple(tuple)): The dataset sharding strategy.
        """
        self.dataset_strategy_config = config
        self.check_dataset_strategy_config()
        if isinstance(config, str):
            if config not in ("full_batch", "data_parallel"):
                raise ValueError("For 'AutoParallel.dataset_strategy', the argument "
                                 "'config' must be 'full_batch' or 'data_parallel', but got the value : {}."
                                 .format(config))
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
        if self.dataset_strategy_config is None:
            raise ValueError("dataset_strategy is none in config!!!")        
 
 
    def hsdp(self, optimizer_weight_shard_size=-1, parallel_optimizer_threshold=64, gradient_accumulation_shard=False):
        self._enable_parallel_optimizer = True
        self.optimizer_weight_shard_size = optimizer_weight_shard_size
        self.parallel_optimizer_threshold = parallel_optimizer_threshold
        self.gradient_accumulation_shard = gradient_accumulation_shard
 
    def pipeline(self, split_spec, pipeline_stages=1, pipeline_result_broadcast=False, pipeline_interleave=False,
                 pipeline_scheduler=""):
        # TODO: handle split_spec
        self.pipeline_stages = pipeline_stages
        self.pipeline_result_broadcast = pipeline_result_broadcast
        self.pipeline_interleave = pipeline_interleave
        self.pipeline_scheduler = pipeline_scheduler
 
    def comm_fusion(self, config):
        self.comm_fusion_config = config
 
    def set_force_fp32_communication(self, flag):
        self.force_fp32_communication = flag
 
    def set_alltoall(self, flag):
        self.enable_alltoall = flag
 
    def set_parameter_broadcast(self, flag):
        self._parameter_broadcast = flag
 
    def set_group_ckpt_save_file(self, path):
        self.group_ckpt_save_file = path
 
    def set_dump_local_norm(self, flag):
        self.dump_local_norm = flag
 
    def set_gradients_mean(self, flag):
        self._gradients_mean = flag
 
    def set_gradient_fp32_sync(self, flag):
        self.gradient_fp32_sync = flag
 
    def set_loss_repeated_mean(self, flag):
        self._loss_repeated_mean = flag
 
    def transformer_opt(self, file_path):
        self.transformer_opt_config = file_path
 
    def auto_memory_offload(self, config):
        self.memory_offload_config = config
    
    def set_enable_parallel_optimizer(self, flag):
        self._enable_parallel_optimizer = flag
        
    def set_pipeline_stage_split_num(self, value):
        self._pipeline_stage_split_num = value
 
    @jit() # TODO: add the parallel flag for jit
    def construct(self, inputs):
        if isinstance(inputs, Tensor):
            return self.network(inputs)
        elif isinstance(inputs, (list, tuple)):
            return self.network(*inputs)
        else:
            raise ValueError(f"The type of inputs must be either Tuple[Tensor]/List[Tensor] or Tensor, but got {type(inputs)}.")
 
    @property
    def parallel_mode(self):
        """Return property"""
        return self._parallel_mode
    
    @parallel_mode.setter
    def parallel_mode(self, value):
        """Set property"""
        self._parallel_mode = value   
    
    @property
    def global_rank(self):
        """Return property"""
        return self._global_rank
        
    @property
    def device_num(self):
        """Return property"""
        return self._device_num        
        
    @property
    def dataset_strategy(self):
        """Return property"""
        return self._dataset_strategy         
 
    @property
    def gradients_mean(self):
        """Return property"""
        return self._gradients_mean  
         
    @property
    def parameter_broadcast(self):
        """Return property"""
        return self._parameter_broadcast
 
    @property
    def enable_parallel_optimizer(self):
        """Return property"""  
        return self._enable_parallel_optimizer
    
    @property
    def pipeline_stage_split_num(self):
        """Return property"""        
        return self._pipeline_stage_split_num
