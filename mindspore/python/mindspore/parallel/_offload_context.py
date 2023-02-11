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
"""Context of offload"""
from __future__ import absolute_import
from __future__ import division

import threading

from mindspore._c_expression import OffloadContext
from mindspore._checkparam import Validator


class _OffloadContext:
    """
    _OffloadContext is the configuration for offload.

    Note:
        Create a context through instantiating Context object is not recommended.
        Should use offload_context() to get the context since Context is singleton.
    """
    _instance = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance_lock.acquire()
            cls._instance = object.__new__(cls)
            cls._instance_lock.release()
        return cls._instance

    def __init__(self):
        self._context_handle = OffloadContext.get_instance()

    def check_context_handle(self):
        if self._context_handle is None:
            raise ValueError("Context handle is none in context!!!")

    def set_enable_offload(self, enable_offload):
        self.check_context_handle()
        if not isinstance(enable_offload, bool):
            raise TypeError("For 'set_enable_offload', "
                            "the argument 'enable_offload' must be bool, but got the type : {}."
                            .format(type(enable_offload)))
        self._context_handle.set_enable_offload(enable_offload)

    def get_enable_offload(self):
        self.check_context_handle()
        return self._context_handle.get_enable_offload()

    def set_offload_param(self, offload_param):
        if not isinstance(offload_param, str):
            raise TypeError("For 'set_offload_param().set_offload_param', "
                            "the argument 'offload_param' must be str, but got the type : {}."
                            .format(type(offload_param)))
        self.check_context_handle()
        self._context_handle.set_offload_param(offload_param)

    def get_offload_param(self):
        self.check_context_handle()
        return self._context_handle.get_offload_param()

    def set_offload_path(self, offload_path):
        if not isinstance(offload_path, str):
            raise TypeError("For 'set_offload_path().set_offload_path', "
                            "the argument 'offload_path' must be str, but got the type : {}."
                            .format(type(offload_path)))
        self.check_context_handle()
        self._context_handle.set_offload_path(offload_path)

    def get_offload_path(self):
        self.check_context_handle()
        return self._context_handle.get_offload_path()

    def set_offload_checkpoint(self, offload_checkpoint):
        if not isinstance(offload_checkpoint, str):
            raise TypeError("For 'set_offload_checkpoint().set_offload_checkpoint', "
                            "the argument 'offload_checkpoint' must be str, but got the type : {}."
                            .format(type(offload_checkpoint)))
        self.check_context_handle()
        self._context_handle.set_offload_checkpoint(offload_checkpoint)

    def get_offload_checkpoint(self):
        self.check_context_handle()
        return self._context_handle.get_offload_checkpoint()

    def set_offload_ddr_size(self, offload_ddr_size):
        self.check_context_handle()
        Validator.check_positive_int(offload_ddr_size)
        self._context_handle.set_offload_ddr_size(offload_ddr_size)

    def get_offload_ddr_size(self):
        self.check_context_handle()
        return self._context_handle.get_offload_ddr_size()

    def set_offload_disk_size(self, offload_disk_size):
        self.check_context_handle()
        Validator.check_positive_int(offload_disk_size)
        self._context_handle.set_offload_disk_size(offload_disk_size)

    def get_offload_disk_size(self):
        self.check_context_handle()
        return self._context_handle.get_offload_disk_size()

    def set_enable_aio(self, enable_aio):
        self.check_context_handle()
        if not isinstance(enable_aio, bool):
            raise TypeError("For 'set_enable_aio', "
                            "the argument 'enable_aio' must be bool, but got the type : {}."
                            .format(type(enable_aio)))
        self._context_handle.set_enable_aio(enable_aio)

    def get_enable_aio(self):
        self.check_context_handle()
        return self._context_handle.get_enable_aio()

    def set_aio_block_size(self, aio_block_size):
        self.check_context_handle()
        Validator.check_positive_int(aio_block_size)
        self._context_handle.set_aio_block_size(aio_block_size)

    def get_aio_block_size(self):
        self.check_context_handle()
        return self._context_handle.get_aio_block_size()

    def set_aio_queue_depth(self, aio_queue_depth):
        self.check_context_handle()
        Validator.check_positive_int(aio_queue_depth)
        self._context_handle.set_aio_queue_depth(aio_queue_depth)

    def get_aio_queue_depth(self):
        self.check_context_handle()
        return self._context_handle.get_aio_queue_depth()


_OFFLOAD_CONTEXT = None


def offload_context():
    global _OFFLOAD_CONTEXT
    if _OFFLOAD_CONTEXT is None:
        _OFFLOAD_CONTEXT = _OffloadContext()
    return _OFFLOAD_CONTEXT
