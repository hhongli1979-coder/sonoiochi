from mindspore.train.callback._callback import Callback
from mindspore import Tensor
import mindspore
import numpy as np

class LearningRateScheduler(Callback):
    def __init__(self,learning_rate_function):
        super(LearningRateScheduler, self).__init__()
        self.learning_rate_function=learning_rate_function
    
    def step_end(self, run_context):
        cb_params = run_context.original_args()
        arr_lr=cb_params.optimizer.learning_rate.asnumpy()
        lr=float(np.array2string(arr_lr))
        new_lr=self.learning_rate_function(lr,cb_params.cur_step_num)
        if lr!=new_lr:
            cb_params.optimizer.learning_rate=Tensor(new_lr,mindspore.float32)
            print(f'learning_rate change to {new_lr}')
