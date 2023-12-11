# Copyright 2020 Huawei Technologies Co., Ltd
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
from mindspore import log as logger


def merge_folders(source_folder, target_folder):
    """
    Move current folder to target folder.
    """
    for item in os.listdir(source_folder):
        source = os.path.join(source_folder, item)
        target = os.path.join(target_folder, item)

        if os.path.exists(target):
            if os.path.isdir(source):
                merge_folders(source, target)
            else:
                # TODO: 重写
                logger.warning(f"The file {item} is exist in {target_folder}")
        else:
            shutil.move(source, target)


class ProfilerMonitor(Callback):
    """
    Monitor the profiler in train.
    """

    def __init__(self, output_path, **kwargs):
        super(ProfilerMonitor, self).__init__()
        self.output_path = output_path
        rank_id = int(os.getenv('RANK_ID', '0'))
        self.sock = [0] * 8
        self.thread = [0] * 8
        self.sock_path = [0] * 8
        self.LISTEN = [True] * 8
        self.sock_path[rank_id] = './ms' + str(rank_id) + '.sock'
        self.sock[rank_id] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock[rank_id].bind(self.sock_path[rank_id])
        self.sock[rank_id].listen(1)
        self.thread = threading.Thread(target=self.listen_thread, args=())
        self.thread.start()

        self.profiler = ms.Profiler(start_profile=False, output_path=os.path.join(self.output_path, 'current'))
        self.begin_label = 0
        self.analyze_label = 0
        self.step = 2
        self.begin = False

    def on_train_step_begin(self, run_context):
        if self.begin_label >= 1:
            self.begin = True
            self.profiler.start()
        else:
            self.begin = False

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        epoch_num = cb_params.cur_epoch_num
        step_num = cb_params.cur_step_num
        sink_size = int(step_num / epoch_num)
        if self.begin:
            if self.analyzelabel:
                self.profiler.analyze()
            self.profiler.stop()
            if cb_params.dataset_sink_mode is True:
                self.begin_label -= sink_size
            else:
                self.begin_label -= 1
            step_path = os.path.join(self.output_path, str(step_num))
            # TODO: Don't use output path.
            merge_folders(self.output_path, step_path)

    def listen_thread(self):
        """
        function for creating listening thread using socket.
        """
        rank_id = int(os.getenv('RANK_ID', '0'))
        while self.LISTEN[rank_id]:
            connection, _ = self.sock[rank_id].accept()
            data = connection.recv(1024)
            if data:
                split_data = data.decode().split()
                if split_data[-1] == 'stoplisten':
                    connection.sendall(b'stoplisten command receive')
                    connection.close()
                    self.sock[rank_id].close()
                    os.remove(self.sock_path[rank_id])
                    self.LISTEN = False
                    break
                elif split_data[-1] == 'check':
                    if self.begin_label == 0:
                        connection.sendall(b'profiler off')
                    else:
                        connection.sendall(b'profiler on')
                elif split_data[-1] == 'userstop':
                    connection.sendall(b'userstop command receive')
                    self.begin_label = 0
                cmd, self.step, analyze = split_data[-3:]
                if cmd == 'userstart':
                    connection.sendall(b'userstart command receive')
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
