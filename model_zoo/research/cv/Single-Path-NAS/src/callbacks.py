import mindspore
import mindspore.nn as nn
from mindspore.train.callback._callback import Callback
from mindspore.train.serialization import save_checkpoint
import os
import numpy as np
import mindspore.ops as ops
from mindspore import Tensor


class PerformanceCallback(Callback):
    """
    Training performance callback.

    Args:
        per_print_times (int): Print the accuracy each every time. Default: 1.
        val_percent (float): the percent of validation data
    """

    def __init__(self,
                 model,
                 val_dataset,
                 save_path='checkpoint',
                 metrics=['top_1_accuracy', 'top_5_accuracy']):
        super(PerformanceCallback, self).__init__()
        self._model = model
        self._val_dataset = val_dataset
        if 'top_1_accuracy' not in metrics:
            raise ValueError("top_1_accuracy must in metrics.")
        self._metrics = metrics
        self._save_path = save_path
        self._best_acc = 0.
        self.mkdirs()
        self.topk = ops.TopK(sorted=True)

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()

        val_top1 = []
        val_top5 = []
        results = self._model.eval(self._val_dataset)
        val_top1.append(results[self._metrics[0]])
        val_top5.append(results[self._metrics[1]])

        print(f"epoch: {cb_params.cur_epoch_num}"
              f" top_1_accuracy: {round(np.mean(val_top1)*100,2)}%"
              f" top_5_accuracy: {round(np.mean(val_top5)*100,2)}%"
              , flush=True)#f"epoch: {cb_params.} "
        if np.mean(val_top1) > self._best_acc:
            self._best_acc = np.mean(val_top1)
            if isinstance(self._best_acc, Tensor) and isinstance(self._best_acc.asnumpy(), np.ndarray):
                best_acc = self._best_acc.asnumpy()
            ckpt_file = os.path.join(self._save_path, f'epoch: {cb_params.cur_epoch_num}'
                                                      f'_top_1_accuracy: {round(self._best_acc*100, 2)}%'
                                                      f'_model_checkpoint.ckpt')
            save_checkpoint(cb_params.train_network, ckpt_file)

    def mkdirs(self):
        if not os.path.exists(self._save_path):
            os.mkdir(self._save_path)



