from mindspore import jit, Tensor
from mindspore.nn.cell import Cell
from mindspore.communication.management import get_rank, get_group_size

class AutoParallel(Cell):
    def __init__(self, network, search_mode="sharding_propagation"):
        super(AutoParallel,self).__init__()
        self.network = network
        self._search_mode = search_mode
        self._pipeline_stages = 1 
        self._device_num = get_group_size()
        self._global_rank = get_rank()
        self._parallel_mode = "auto_parallel"
        self._enable_parallel_optimizer = False 
 
        self._load_strategy_file_path = ""  # strategy_ckpt_config
        self._save_strategy_file_path = ""  # strategy_ckpt_config
        self._only_trainable_params = True  # strategy_ckpt_config
 
        self._dataset_strategy = None
        self._dataset_strategy_config = None  # dataset_strategy
 
        self._enable_parallel_optimizer = False  # parallel_optimizer_config
        self._optimizer_weight_shard_size = -1  # parallel_optimizer_config
        self._parallel_optimizer_threshold = 64  # parallel_optimizer_config
        self._gradient_accumulation_shard = False  # parallel_optimizer_config
 
        self._pipeline_stages = 1  # pipeline_stages
        self._pipeline_result_broadcast = False  # pipeline_result_broadcast
        self._pipeline_interleave = False  # pipeline_config
        self._pipeline_scheduler = ""  # pipeline_config
 
        self._comm_fusion_config = dict()  # comm_fusion
 
        self._force_fp32_communication = False # force_fp32_communication
        self._enable_alltoall = False  # enable_alltoall
        self._parameter_broadcast = False # parameter_broadcast
        self._group_ckpt_save_file = ""  # group_ckpt_save_file
        self._dump_local_norm = False  # dump_local_norm
        self._gradients_mean = False  # gradients_mean
        self._gradient_fp32_sync = False  # gradient_fp32_sync
        self._loss_repeated_mean = False  # loss_repeated_mean
 
        self._memory_offload_config = dict()  # context.set_offload_context
        self._transformer_opt_config = ""  # ascend_config


    @property
    def parallel_mode(self):
        return self._parallel_mode
    
    @parallel_mode.setter
    def parallel_mode(self, value):
        self._parallel_mode = value

    @property
    def search_mode(self):
        return self._search_mode
    
    @search_mode.setter
    def search_mode(self, value):
        self._search_mode = value
    
    @property
    def device_num(self):
        return self._device_num
    
    @device_num.setter
    def device_num(self, value):
        self._device_num = value
    
    @property
    def global_rank(self):
        return self._global_rank
    
    @global_rank.setter
    def global_rank(self, value):
        self._global_rank = value

    @property
    def parameter_broadcast(self):
        return self._parameter_broadcast
    
    @jit()
    def construct(self, inputs):
        if isinstance(inputs, Tensor):
            return self.network(inputs)
        elif isinstance(inputs, (list, tuple)):
            return self.network(*inputs)
        else:
            raise ValueError(f"The type of inputs must be either Tuple[Tensor]/List[Tensor] or Tensor, but got {type(inputs)}.")