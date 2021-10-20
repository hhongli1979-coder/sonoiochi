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
# ==============================================================================
"""An example of training a network for multi-device-queue scenario
(one MindData instance preparing data and feeding to multiple devices)"""

import os
from builtins import range, super

from mindspore import context
from mindspore.train import Model
from mindspore.ops import operations as P
import mindspore.dataset as ds
import mindspore.nn as nn
from mindspore.train.callback import Callback


def create_model():
    """ define and return a model"""

    class Net(nn.Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.print = P.Print()

        def construct(self, x, y):
            pid = os.getpid()
            self.print(f"{pid}: {x}")
            return x

    net = Net()
    model_ = Model(net)

    return model_


def create_dataset(num_devices):
    """create a dataset"""
    my_data = []

    # generate a 4*4 image (all RGB values are set to 0.0)
    img = []
    for _ in range(4):
        tmp = [(0.0, 0.0, 0.0)] * 4
        img.append(tuple(tmp))
    my_data.append([img])

    # generate a 4*4 label (set to 1.0 for all pixels)
    label = []
    for _ in range(4):
        tmp = [1.0] * 4
        label.append(tuple(tmp))
    my_data.append([label])

    my_data = tuple(my_data)
    print('data:')
    print(my_data)

    col_names = ["img", "label"]

    data_ = ds.NumpySlicesDataset(data=my_data, column_names=col_names, shuffle=False)
    return data_


if __name__ == "__main__":
    devices = [1, 2]
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    context.set_auto_parallel_context(dataset_strategy=((1, 1, 1, len(devices)), (1, 1, len(devices))))
    data = create_dataset(len(devices))
    model = create_model()


    class PrintInfo(Callback):
        """PrintInfo class"""
        def begin(self, run_context):
            pid = os.getpid()
            print(pid, "[CB] Training has started.")

        def end(self, run_context):
            pid = os.getpid()
            print(pid, "[CB] Training has ended.")

        def step_begin(self, run_context):
            cb_params = run_context.original_args()
            pid = os.getpid()
            print(pid, "[CB] step_num: ", cb_params.cur_step_num, " has started.")

        def epoch_begin(self, run_context):
            cb_params = run_context.original_args()
            pid = os.getpid()
            print(pid, "[CB]  epoch_num: ", cb_params.cur_epoch_num, " has started.")

        def step_end(self, run_context):
            cb_params = run_context.original_args()
            pid = os.getpid()
            print(pid, "[CB] step_num: ", cb_params.cur_step_num, " has ended.")

        def epoch_end(self, run_context):
            cb_params = run_context.original_args()
            pid = os.getpid()
            print(pid, "[CB] epoch_num: ", cb_params.cur_epoch_num, " has ended.")


    cb = PrintInfo()

    ds.train_on_multiple_devices(train_dataset=data, model=model, devices=devices, epoch=2, callbacks=cb)
