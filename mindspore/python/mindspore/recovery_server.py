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
"""Recovery Server."""

import threading
import socket
import time
import json

from mindspore import log as logger


class ServerConfig:
    """server config
        msg_type = {"type": "[D2H, RECOVERY]", "status": "[True, False]"}
    """
    # signal type received from client
    START_D2H = "0"         # start d2h copy
    RECOVERY_DONE = "1"     # os recovery done

    # signal type sent to client
    D2H_CONFIRM = "2"       # d2h copy confirm
    D2H_DONE = "3"          # d2h copy done
    RECOVERY_CONFIRM = "4"  # os recovery confirm
    RESET_DONE = "5"        # load ckpt and reset dataset done
    # others
    CLOSE_SOCKET = "6"      # close socket thread

    TypeMapping = {
        # signal type received from client
        START_D2H: "start d2h copy",
        RECOVERY_DONE: "os recovery done",

        # signal type sent to client
        D2H_CONFIRM: "d2h copy confirm",
        D2H_DONE: "d2h copy done",
        RECOVERY_CONFIRM: "os recovery confirm",
        RESET_DONE: "load checkpoint and reset dataset done",
        # close
        CLOSE_SOCKET: "close socket thread"
    }

    HOST_PORT = {
        "HOST": "localhost",
        "PORT": 12306  # TODO(端口存在被占用风险，需动态选择)
    }


def ConvertMsgType(job_type):
    """
    convert type
    :param job_type: type_id
    :return:
    """
    if job_type in ServerConfig.TypeMapping:
        return ServerConfig.TypeMapping[job_type]
    else:
        return "Unknown type: " + job_type


class SocketListenerThread(threading.Thread):
    def __init__(self, host, port):
        super().__init__()
        self.host = host
        self.port = port
        self.sock = None
        self.conn = None
        self.addr = None
        self.running = True
        self.recovery_status = False
        self.d2h_start = False
        self.reload_ckpt = False
        self.lock = threading.Lock()

    def send_msg(self, msg):
        """
        send msg to client
        :param msg: json style
        :return:
        """
        if self.conn is not None:
            try:
                msg = json.dumps(msg, indent=4)
                self.conn.sendall(msg.encode())
            except BaseException as e:
                raise RuntimeError(e.__str__() + " \nSend msg failed, please check msg style or connect status. msg:" \
                                   + msg + ", conn:" + self.conn + ", peer addr:" + self.addr)

    def _receive_msg(self):
        """receive msg from client"""
        if self.conn is not None:
            return self.conn.recv(1024).decode()

    def get_reload_ckpt_flag(self):
        """get reload ckpt flag"""
        # with self.lock:
        return self.reload_ckpt

    def reset_reload_ckpt_flag(self, flag):
        """reset reload ckpt flag"""
        # with self.lock:
        self.reload_ckpt = flag

    def get_recovery_status(self):
        """get recovery status"""
        # with self.lock:
        return self.recovery_status

    def reset_recovery_flag(self, flag):
        """reset recovery flag after recovery done, like reset_dataset, load_ckpt"""
        # with self.lock:
        self.recovery_status = flag

    def reset_running_flag(self, flag):
        """reset running flag after process end"""
        # with self.lock:
        self.running = flag

    def reset_d2h_start_flag(self, flag):
        """reset flag after d2h done"""
        # with self.lock:
        self.d2h_start = flag

    def get_d2h_start_flag(self):
        """start d2h copy"""
        # with self.lock:
        return self.d2h_start

    def _handle_d2h(self):
        if not self.running:
            logger.warning(f"Recovery server is not running or had closed, please check.")
            return
        self.reset_d2h_start_flag(True)
        job_id = ServerConfig.D2H_CONFIRM
        msg = {"type": job_id,
               "msg": ConvertMsgType(job_id),
               "status": True}
        self.send_msg(json.dumps(msg))  # not necessary

    def _handle_recovery(self):
        if not self.running:
            logger.warning(f"Recovery server is not running or had closed, please check.")
            return
        self.reset_reload_ckpt_flag(True)
        self.reset_recovery_flag(True)
        job_id = ServerConfig.RECOVERY_CONFIRM
        msg = {"type": job_id,
               "msg": ConvertMsgType(job_id),
               "status": True}
        self.send_msg(json.dumps(msg))  # not necessary

    def _handle_message(self, message):
        """process msg"""
        with self.lock:
            logger.info(f"Received signal: {message} from client: {self.addr}")
            try:
                json_parse = json.loads(message)
                job_type = json_parse.get("type", "")
                if job_type == ServerConfig.START_D2H:
                    self._handle_d2h()
                elif job_type == ServerConfig.RECOVERY_DONE:
                    self._handle_recovery()
                elif job_type == ServerConfig.CLOSE_SOCKET:
                    logger.info(f"Close socket thread.")
                    self.running = False
                    self.recovery_status = False
                    self.d2h_start = False
                    self.reload_ckpt = False
                    self.sock.close()
                else:
                    logger.info(f"No handle func for signal [{job_type}].")
                    msg = {"type": job_type,
                           "msg": "No handle func for signal [" + job_type + "].",
                           "status": False}
                    self.send_msg(json.dumps(msg))  # not necessary
            except json.decoder.JSONDecodeError:
                logger.error(f"Received invalid message. the msg format should be json style, but got: {message}")
                return

    def _receive_and_process_message(self):
        """process msg"""
        while self.running and self.conn:
            data = self._receive_msg()
            if not data:
                break
            self._handle_message(data)
            if not self.running:
                break

    def run(self):
        """start listening """
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind((self.host, self.port))
        self.sock.listen()

        while self.running:
            try:
                self.conn, self.addr = self.sock.accept()
                logger.info(f"Connected by: {self.addr}")
                self._receive_and_process_message()
            except Exception as e:
                logger.error(f"Connection failed : {e.__str__()}.")
                break
            if not self.running:
                break
