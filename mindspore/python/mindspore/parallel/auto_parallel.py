from mindspore import jit, Tensor
from mindspore.nn.cell import Cell
from mindspore.parallel._utils import _get_global_rank, _get_device_num

class AutoParallel(Cell):
    def __init__(self, network, search_mode="sharding_propagation"):
        super(AutoParallel,self).__init__()
        self.network = network
        self._search_mode = search_mode
        self._pipeline_stages = 1 
        self._device_num = _get_device_num()
        self._global_rank = _get_global_rank()
        self._parallel_mode = "auto_parallel"
        self._dataset_strategy = None  
        self._enable_parallel_optimizer = False 


    @property
    def parallel_mode(self):
        return self._parallel_mode
    
    @parallel_mode.setter
    def parallel_mode(self, value):
        self._parallel_mode = value
    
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
    
    @jit()
    def construct(self, inputs):
        if isinstance(inputs, Tensor):
            return self.network(inputs)
        elif isinstance(inputs, (list, tuple)):
            return self.network(*inputs)
        else:
            raise ValueError(f"The type of inputs must be either Tuple[Tensor]/List[Tensor] or Tensor, but got {type(inputs)}.")