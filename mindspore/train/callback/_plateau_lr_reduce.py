# Copyright 2021 Huawei Technologies Co., Ltd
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
"""PlateauLRReduce Callback class."""

import numpy as np
import mindspore.common.dtype as mstype
from mindspore.common.tensor import Tensor
from mindspore.ops import functional as F
from ._callback import Callback


def get_train_loss(cb_params):
    loss = cb_params.net_outputs
    if isinstance(loss, (tuple, list)):
        if isinstance(loss[0], Tensor) and isinstance(loss[0].asnumpy(), np.ndarray):
            loss = loss[0]
    if isinstance(loss, Tensor) and isinstance(loss.asnumpy(), np.ndarray):
        loss = np.mean(loss.asnumpy())
    cur_step_in_epoch = (cb_params.cur_step_num - 1) % cb_params.batch_num + 1
    if isinstance(loss, float) and (np.isnan(loss) or np.isinf(loss)):
        raise ValueError("epoch: {} step: {}. Invalid loss, terminating training.".format(cb_params.cur_epoch_num,
                                                                                          cur_step_in_epoch))
    return loss


class PlateauLRReduce(Callback):
    """
    When the monitored metric is no longer optimized, the learning rate is reduced according to the incoming proportion.

    Args:
        monitor (str): monitored metrics
        factor (float): factor that reduce learning rate
        patience (int): number of epoch that do not improve, after which the learning rate will reduce
        log_print (int): 0: not print update message, 1: print update message
        mode (str): one of `{'auto', 'min', 'max'}`. In `'max'` mode the learning rate will be reduce when the quantity
         monitored has stopped increasing; In `'min'` mode it will be reduce when the quantity monitored has stopped
         decreasing; In `'auto'` mode, the direction is automatically inferred from the name of the monitored quantity
        min_delta (float): threshold of measuring the new optimum
        cool_period (int): number of epochs to wait before resuming normal operation after learning rate has been
         reduced
        min_lr (float): lower bound on the learning rate
        model (mindspore.train.model.Model): network model
        eval_dataset (Dataset): validate dataset, used to calculate the loss and accuracy of evaluation dataset
        dataset (str): one of `{'train', 'eval'}`, specifies whether to use train dataset or evaluation dataset for the
         monitored indicators

    Raises:
        ValueError: If factor is great than one.
        ValueError: If mode is not one of [max, min, auto].
        ValueError: If dataset is not one of [train, eval].
    """

    def __init__(self, monitor='train_loss', factor=0.1, patience=10, log_print=0, mode='auto', min_delta=1e-4,
                 cool_period=0, min_lr=0, model=None, eval_dataset=None, dataset='train'):
        super(PlateauLRReduce, self).__init__()
        self.monitor = monitor
        self.factor = factor
        self.mode = mode
        self.min_delta = min_delta
        self.dataset = dataset
        self.patience = patience
        self.log_print = log_print
        self.cool_period = cool_period
        self.min_lr = min_lr
        self.model = model
        self.eval_dataset = eval_dataset
        self.cool_down_num = 0
        self.work_num = 0
        self.last_value = 0
        self.curr_lr = 0
        self._check_and_init()

    def _check_and_init(self):
        if self.factor >= 1.0:
            raise ValueError('factor cannot be great than 1.')
        if self.factor < 0:
            raise ValueError('factor cannot be less than 0.')
        if self.patience < 0:
            raise ValueError('patience cannot be less than 0.')
        if self.log_print < 0:
            raise ValueError('log_print should be one of [0,1].')
        if self.min_delta < 0:
            raise ValueError('min_delta cannot be less than 0.')
        if self.cool_period < 0:
            raise ValueError('cool_period cannot be less than 0.')
        if self.min_lr < 0:
            raise ValueError('min_lr cannot be less than 0.')
        if self.mode not in ['max', 'min', 'auto']:
            raise ValueError('mode {} is unknown. mode should one of [max, min, auto]'.format(self.mode))
        if self.dataset not in ['train', 'eval']:
            raise ValueError('dataset {} is unknown. dataset should one of [train, eval]'.format(self.dataset))
        if self.dataset == 'train':
            self.is_train = True
            self.is_eval = False
        else:
            self.is_train = False
            self.is_eval = True
        if self.is_eval:
            if self.eval_dataset is None:
                raise ValueError('No validation dataset provided.')
            if self.model is None:
                raise ValueError('No model provided.')
        if self.mode == 'min' or (self.mode == 'auto' and 'acc' not in self.monitor):
            self.is_plateau = lambda current, last: np.greater(current, last - self.min_delta)
            self.last_value = np.Inf
            self.mode = 'min'
        else:
            self.is_plateau = lambda current, last: np.less(current, last + self.min_delta)
            self.last_value = -np.Inf
            self.mode = 'max'
        if self.is_train and self.mode == 'max' and self.model is None:
            raise ValueError('No model provided.')

    def _reduce_learn_rate(self, cb_params):
        self.curr_lr = self.curr_lr * self.factor
        self.curr_lr = max(self.curr_lr, self.min_lr)
        F.assign(cb_params.optimizer.learning_rate, Tensor(self.curr_lr, mstype.float32))
        if self.log_print != 0:
            print(f'At epoch {cb_params.cur_epoch_num}, reduce learning rate to {self.curr_lr}.')
        self.cool_down_num = self.cool_period
        self.work_num = 0

    def in_cool_down_term(self):
        return self.cool_down_num > 0

    def begin(self, run_context):
        self._check_and_init()

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        self.curr_lr = float(np.array2string(cb_params.optimizer.learning_rate.asnumpy()))
        if self.curr_lr <= self.min_lr:
            return

        if self.in_cool_down_term():
            self.cool_down_num -= 1
            self.work_num = 0
            return

        if self.mode == 'min':
            curr_loss = 0
            if self.is_train:
                curr_loss = get_train_loss(cb_params)
            if self.is_eval:
                curr_loss = self.model.eval(self.eval_dataset, dataset_sink_mode=False)['loss']
            if self.is_plateau(curr_loss, self.last_value):
                self.work_num += 1
            else:
                self.work_num = 0
            self.last_value = curr_loss
        if self.mode == 'max':
            curr_acc = 0
            if self.is_train:
                curr_acc = self.model.eval(cb_params.train_dataset, dataset_sink_mode=False)['Accuracy']
            if self.is_eval:
                curr_acc = self.model.eval(self.eval_dataset, dataset_sink_mode=False)['Accuracy']
            if self.is_plateau(curr_acc, self.last_value):
                self.work_num += 1
            else:
                self.work_num = 0
            self.last_value = curr_acc

        if self.work_num >= self.patience:
            self._reduce_learn_rate(cb_params)
