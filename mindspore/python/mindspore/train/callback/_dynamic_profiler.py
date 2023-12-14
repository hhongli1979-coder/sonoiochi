# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Dynamic Profiler Callback class."""

import threading
import socket
import os
import shutil
import mindspore as ms

from mindspore.train.callback._callback import Callback


class ProfilerMonitor(Callback):
    """
    Monitor the profiler in train.
    """

    def __init__(self, **kwargs):
        super(ProfilerMonitor, self).__init__()
        if kwargs.get("data_step_path") is None:
            self.output_path = './data_step'
        else:
            self.output_path = kwargs.get("data_step_path")
        self.rank_id = int(os.getenv('RANK_ID', '0'))
        self.rank_num = 16
        self.sock = [0] * self.rank_num
        self.sock_path = [0] * self.rank_num
        self.LISTEN = [True] * self.rank_num
        self.sock_path[self.rank_id] = './ms' + str(self.rank_id) + '.sock'
        self.sock[self.rank_id] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock[self.rank_id].bind(self.sock_path[self.rank_id])
        self.sock[self.rank_id].listen(1)
        self.thread = threading.Thread(target=self.listen_thread, args=())
        self.thread.start()

        self.profiler = ms.Profiler(start_profile=False, output_path=os.path.join(self.output_path, 'current'))
        self.begin_label = 0
        self.analyzelabel = 0
        self.step = 2

    def on_train_step_begin(self, run_context):
        if self.begin_label >= 1:
            self.begin = True
            self.profiler.start()
        else:
            self.begin = False

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        cur_epoch_num = cb_params.cur_epoch_num
        epoch_num = cb_params.epoch_num
        cur_step_num = cb_params.cur_step_num
        sink_size = int(cur_step_num/cur_epoch_num)
        if self.begin:
            self.profiler.stop()
            if self.analyzelabel:
                self.profiler.analyse()
            if cb_params.dataset_sink_mode is True:
                self.begin_label -= sink_size
            else:
                self.begin_label -= 1
            step_path = os.path.join(self.output_path, str(cur_step_num))
            shutil.move(self.profiler.output_path, step_path)
        if epoch_num == cur_epoch_num:
            sock = [0] * self.rank_num
            sock[self.rank_id] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock[self.rank_id].connect(self.sock_path[self.rank_id])
            sock[self.rank_id].sendall(b'stoplisten')

    def listen_thread(self):
        """
        function for creating listening thread using socket.
        """
        while self.LISTEN[self.rank_id]:
            connection, _ = self.sock[self.rank_id].accept()
            data = connection.recv(1024)
            if data:
                split_data = data.decode().split()
                if split_data[-1] == 'stoplisten':
                    connection.close()
                    self.sock[self.rank_id].close()
                    os.remove(self.sock_path[self.rank_id])
                    self.LISTEN[self.rank_id] = False
                    break
                elif split_data[-1] == 'check':
                    if self.begin_label == 0:
                        connection.sendall(b'profiler off')
                    else:
                        connection.sendall(b'profiler on')
                elif split_data[-1] == 'userstop':
                    self.begin_label = 0
                cmd, self.step, analyze = split_data[-3:]
                if cmd == 'userstart':
                    self.begin_label = int(self.step)
                    step_path = os.path.join(self.output_path, str(self.begin_label))
                    if not os.path.exists(step_path):
                        os.mkdir(step_path)
                else:
                    connection.sendall(b'Unknown command')
                if analyze == 'analyze':
                    self.analyzelabel = True
                else:
                    connection.sendall(b'Unknown command')
            connection.close()
