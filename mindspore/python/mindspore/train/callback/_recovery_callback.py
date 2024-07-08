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
"""socket connect when recovery"""
from __future__ import absolute_import

import os
import time
import json
import threading
import socket
from mindspore import context
from mindspore import log as logger
from mindspore.dataset.engine.datasets import _reset_training_dataset
from mindspore.recovery_server import SocketListenerThread, ServerConfig, ConvertMsgType
from mindspore.train.callback._callback import Callback
from mindspore.train.serialization import save_checkpoint, load_param_into_net


class RecoveryCallback(Callback):
    def __init__(self):
        super(RecoveryCallback, self).__init__()
        self.listener_thread = None
        self.running = False
        # self._recovery_epoch = 0
        # self._recovery_step = 0
        self.d2h_copy_success = True
        self.lock = threading.Lock()

    def _start_listener_thread(self):
        """
        Start listener thread
        :return:
        """
        if os.environ.get("MS_ENV_ENABLE_RECOVERY") != "1":
            return
        if not self.listener_thread or not self.listener_thread.is_alive():
            self.listener_thread = SocketListenerThread(ServerConfig.HOST_PORT["HOST"], ServerConfig.HOST_PORT["PORT"])
            self.listener_thread.start()
            self.running = True

    def _stop_listener_thread(self):
        """Stop listener thread"""
        if self.listener_thread:
            # send close socket thread signal
            try:
                tmp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tmp.connect((ServerConfig.HOST_PORT["HOST"], ServerConfig.HOST_PORT["PORT"]))
                msg = {"type": ServerConfig.CLOSE_SOCKET,
                       "msg": ConvertMsgType(ServerConfig.CLOSE_SOCKET),
                       "status": True}
                msg = json.dumps(msg)
                tmp.sendall(msg.encode())
            except Exception as e:
                logger.error(f"Send close socket thread signal failed, error: {e}")
            self.listener_thread.join()
            self.listener_thread = None

    def _check_need_d2h_flag(self):
        """
        check d2h copy flag
        :return:
        """
        if not self.running:
            return False
        return self.listener_thread.get_d2h_start_flag()

    def _reset_d2h_flag(self, flag):
        """
        reset d2h copy flag after doh_copy done
        :param flag:
        :return:
        """
        if not self.running:
            return
        self.listener_thread.reset_d2h_start_flag(flag)

    def _check_reload_ckpt_flag(self):
        """
        check reload checkpoint flag
        :return:
        """
        if not self.running:
            return False
        return self.listener_thread.get_reload_ckpt_flag()

    def _reset_reload_ckpt_flag(self, flag):
        """
        reset reload checkpoint flag after load_checkpoint done
        :param flag:
        :return:
        """
        if not self.running:
            return False
        return self.listener_thread.reset_reload_ckpt_flag(flag)

    def _check_recovery_status(self):
        """
        check recovery status
        :return:
        """
        if not self.running:
            return False
        return self.listener_thread.get_recovery_status()

    def _reset_recovery_status(self, flag):
        """
        reset recovery status after recovery done
        :param flag:
        :return:
        """
        if not self.running:
            return
        self.listener_thread.reset_recovery_flag(flag)

    def _send_msg(self, msg):
        """
        send mag to client
        :param msg:
        :return:
        """
        if not self.running:
            return
        self.listener_thread.send_msg(msg)

    def _do_d2h_copy(self, cb_params, run_context):
        """
        start checkpoint d2h copy, no need serialization. save epoch_size, step_size.
        :return:
        """
        if not self._check_need_d2h_flag():
            return
        try:
            # self._recovery_epoch = self._current_epoch_num
            # self._recovery_step = cb_params.cur_step_num
            self.weights_dict = save_checkpoint(cb_params.train_network, "./tmp_recovery.ckpt", need_save=False)
            job_id = ServerConfig.D2H_DONE
            msg = {"type": job_id,
                   "msg": ConvertMsgType(job_id),
                   "status": True}
            self._send_msg(json.dumps(msg))
        except Exception as e:
            # using latest saved checkpoint file if d2h copy failed
            detail = ", d2h copy failed, error:" + e.__str__() + ", it will use latest saved ckpt at recovery status."
            job_id = ServerConfig.D2H_DONE
            msg = {"type": job_id,
                   "msg": ConvertMsgType(job_id) + detail,
                   "status": False}
            self.d2h_copy_success = False
            self._send_msg(json.dumps(msg))
        self._reset_d2h_flag(False)

    def _do_normal_process(self, enable_recovery):
        # 1 load ckpt into net
        # 2 reset dataset
        if not self.d2h_copy_success:
            pass
            # todo(using the latest saved checkpoint if d2h copy failed)
            # TODO()
        pass

    def _do_abnormal_process(self, enable_recovery, cb_params, dataset_helper):
        # 1 load ckpt into net
        # 2 reset dataset
        if not self.d2h_copy_success:
            # todo(using the latest saved checkpoint if d2h copy failed)
            # TODO()
            pass

        if enable_recovery:
            load_param_into_net(cb_params.train_network, self.weights_dict, False)
            is_graph_mode = context.get_context("mode") == context.GRAPH_MODE
            step = cb_params.cur_step_num - dataset_helper.sink_size() if is_graph_mode else cb_params.cur_step_num - 1
            _reset_training_dataset(step, dataset_helper.iter.dataset.get_dataset_size())

    def _do_recovery(self, cb_params, dataset_helper):
        """
        reload checkpoint, reset dataset
        :return:
        """
        if not self._check_reload_ckpt_flag():
            return
        # todo(env to enable recovery)
        # enable_recovery =
        # _get_recovery_context("enable_recovery") and context.get_context("mode") == context.GRAPH_MODE
        enable_recovery = True
        logger.info(f"start load ckpt and reset dataset")
        self._do_abnormal_process(enable_recovery, cb_params, dataset_helper)
        # self._do_normal_process(enable_recovery) todo( recovery normal process)
        job_id = ServerConfig.RESET_DONE
        msg = {"type": job_id,
               "msg": ConvertMsgType(job_id),
               "status": True}
        self._send_msg(json.dumps(msg))
        self._reset_reload_ckpt_flag(False)
        self._reset_recovery_status(False)

    def on_train_begin(self, run_context):
        with self.lock:
            self._start_listener_thread()

    def on_train_end(self, run_context):
        with self.lock:
            self._stop_listener_thread()

    def on_train_step_begin(self, run_context):
        with self.lock:
            cb_params = run_context.original_args()
            dataset_helper = cb_params.dataset_helper
            self._do_recovery(cb_params, dataset_helper)

    def on_train_step_end(self, run_context):
        with self.lock:
            if self._check_need_d2h_flag():
                cb_params = run_context.original_args()
                self._do_d2h_copy(cb_params, run_context)
                while not self._check_recovery_status():
                    logger.warning(f"waiting for recovery flag...")
                    time.sleep(2)
