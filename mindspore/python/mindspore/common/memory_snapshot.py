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
"""memory snapshot."""
import socket
import os
import binascii
import stat

from mindspore.common.file_system import FileSystem
from mindspore import log as logger
try:
    from multiprocessing import shared_memory, resource_tracker
except ImportError:
    logger.warning("Memory snapshot are supported only in Python version 3.8 and later.")

SLICE_SIZE = 512 * 1024
_ckpt_fs = FileSystem()

def _save_into_disk_with_ckpt(data, crc_info, tmp_name, ckpt_file_name):
    """Write CKPT bytes data into protobuf file."""
    try:
        with _ckpt_fs.create(tmp_name, *_ckpt_fs.create_args) as f:
            f.write(data)
            if crc_info != 0:
                f.write(crc_info)
        if not os.path.exists(tmp_name):
            logger.warning(f"Rename failed, can't find {tmp_name}, it is possible that multiple processes have "
                           f"simultaneously modified a file.")
        else:
            os.rename(tmp_name, ckpt_file_name)
            os.chmod(ckpt_file_name, stat.S_IRUSR)
    except BaseException as e:
        logger.critical("Failed to save the checkpoint file %s. Maybe don't have the permission to write files, "
                        "or the disk space is insufficient and so on.", ckpt_file_name)
        raise e

class SocketServer:
    """A memory snapshot server that holds memory snapshots and processes operations such as asynchronous
       disk placement.
    """
    def __init__(self, rank, server_address):
        self.ckpt = b""
        self.rank = rank
        self.ckpt_state = False
        self.backup_state = False
        self.crc_check = False
        self.shm = None
        self.backup = None
        self.ckpt_file_name = None
        self.ckpt_size = 0

        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server_address = server_address
        self.sock.bind(self.server_address)
        self.sock.listen(10)

    def wait_and_deal_client_connect(self):
        """Waiting for the connection and processing of the client request."""
        while True:
            connection = self.sock.accept()[0]
            while True:
                data = connection.recv(1024 * SLICE_SIZE)
                raw_data = data.decode("utf-8", "ignore")
                if raw_data == 'load_ckpt':
                    connection.sendall(str(self.ckpt_state).encode())
                    break
                elif raw_data == 'wait_save':
                    connection.sendall(b'True')
                    break
                elif raw_data == 'get_length':
                    connection.sendall(str(self.ckpt_size).encode())
                    break
                elif raw_data == 'save_start':
                    self.ckpt_state = False
                    connection.sendall(b'save_start')
                elif raw_data[:8] == 'save_end':
                    words = raw_data.split(",")
                    self.backup_state = False
                    tmp_name = words[1]
                    self.ckpt_file_name = words[2]
                    self.backup = bytes(self.shm.buf[:(self.ckpt_size - 17)])
                    crc_num = binascii.crc32(self.backup, 0)
                    crc_info = 'crc_num'.encode() + crc_num.to_bytes(10, byteorder='big')
                    self.shm.buf[(self.ckpt_size - 17):] = crc_info
                    self.ckpt_state = True
                    self.backup = True
                    self.backup_state = True
                    _save_into_disk_with_ckpt(self.backup, crc_info, tmp_name, self.ckpt_file_name)
                    break
                elif raw_data[:11] == "ckpt_length":
                    ckpt_length = raw_data[11:]
                    self.ckpt_size = int(ckpt_length)
                    if self.shm is None:
                        self.create_share_memory(self.ckpt_size)
                        connection.sendall(b'Create share_memory successful')
                    else:
                        connection.sendall(b'Shared memory already exists')
                    break
                elif raw_data == 'train_end':
                    connection.close()
                    return
            connection.close()

    def create_share_memory(self, ckpt_size):
        """Create shared memory."""
        shared_memory_name = "memory_cache_" + str(self.rank)
        self.shm = shared_memory.SharedMemory(create=True, size=ckpt_size, name=shared_memory_name)


class SocketClient:
    """Client, which is used to communicate with the memory snapshot server."""
    def __init__(self, server_address):
        self.server_address = server_address

    def connect_to_server(self):
        """Establish a connection to the server."""
        socket.setdefaulttimeout(120)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.server_address)
        return sock

    def close(self, sock):
        """Close the socket connect."""
        sock.close()

    def send_data(self, sock, data):
        """Send info by socket."""
        sock.sendall(data)

    def recv_data(self, sock):
        """Recv the socket info."""
        sock.settimeout(120)
        recv_data = sock.recv(1024*SLICE_SIZE)
        return recv_data


def create_server(rank, socket_file):
    """Create a memory snapshot server."""
    socket_server_obj = SocketServer(rank, socket_file)
    socket_server_obj.wait_and_deal_client_connect()
    if socket_server_obj.shm:
        try:
            share_mem_name = "memory_cache_" + str(socket_server_obj.rank)
            resource_tracker.register("/" + share_mem_name, 'shared_memory')
            socket_server_obj.shm.close()
            socket_server_obj.shm.unlink()
            logger.info("Rank %s unlink shm", socket_server_obj.rank)
        except RuntimeError:
            logger.warning("Rank %s unlink shm failed, maybe removed", socket_server_obj.rank)
        socket_server_obj.shm = None
    cur_path = os.getcwd()
    socket_path = os.path.join(cur_path, "save_server")
    try:
        if os.path.exists(socket_file):
            os.remove(socket_file)
            os.rmdir(socket_path)
    except OSError:
        logger.warning("Can not delete %s", socket_path)


def create_client(socket_file):
    """Create a memory snapshot client."""
    socket_client_obj = SocketClient(socket_file)
    return socket_client_obj
