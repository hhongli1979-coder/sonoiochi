"""TimeMonitor Callback class."""

import time
import numpy as np
from mindspore.common.tensor import Tensor
from ._callback import Callback


class ProgbarLogger(Callback):
    """
    Monitor the time in training.

    Args:
        data_size (int): How many steps are the intervals between print information each time.
            if the program get `batch_num` during training, `data_size` will be set to `batch_num`,
            otherwise `data_size` will be used. Default: None.

    Raises:
        ValueError: If data_size is not positive int.

    """

    def __init__(self):
        super(ProgbarLogger, self).__init__()

    def epoch_end(self, run_context):
        """
        Print process cost time at the end of epoch.

        Args:
           run_context (RunContext): Context of the process running.
        """
        cb_params = run_context.original_args()
        loss = cb_params.net_outputs

        if isinstance(loss, (tuple, list)):
            if isinstance(loss[0], Tensor) and isinstance(loss[0].asnumpy(), np.ndarray):
                loss = loss[0]

        if isinstance(loss, Tensor) and isinstance(loss.asnumpy(), np.ndarray):
            loss = float(np.mean(loss.asnumpy()))

        cur_step_in_epoch = (cb_params.cur_step_num - 1) % cb_params.batch_num + 1

        if isinstance(loss, float) and (np.isnan(loss) or np.isinf(loss)):
            raise ValueError("epoch: {} step: {}. Invalid loss, terminating training.".format(
                cb_params.cur_epoch_num, cur_step_in_epoch))
        if cb_params.eval_metric is not None and cb_params.cur_epoch_num % cb_params.val_frequency == 0:
            format_loss_metric = "epoch: %s step: %s, loss is %s, val: "
            metric_value_tuple = list()
            for metric_name, metric_value in cb_params.eval_metric:
                format_loss_metric += metric_name + ": %s, "
                metric_value_tuple.append(metric_value)
                value = (cb_params.cur_epoch_num, cur_step_in_epoch, loss) + tuple(metric_value_tuple)
            print(format_loss_metric % value, flush=True)
        else:
            print("epoch: %s step: %s, loss is %s" % (cb_params.cur_epoch_num, cur_step_in_epoch, loss), flush=True)
