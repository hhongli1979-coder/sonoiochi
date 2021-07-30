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
"""Context for distributed scheduler"""

import threading
from mindspore._c_expression import SchedulerContext

_scheduler_context = None


class _SchedulerContext:
    """
    _AutoParallelContext is the environment in which operations are executed

    Note:
        Create a context through instantiating Context object is not recommended.
        Should use auto_parallel_context() to get the context since Context is singleton.
    """
    _instance = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._context_handle = SchedulerContext.get_instance()

    def __new__(cls):
        if cls._instance is None:
            cls._instance_lock.acquire()
            cls._instance = object.__new__(cls)
            cls._instance_lock.release()
        return cls._instance

    def check_context_handle(self):
        """
        Check context handle.

        Raises:
            ValueError: If the context handle is none.
        """
        if self._context_handle is None:
            raise ValueError("Context handle is none in context!!!")

    def enable_distributed_scheduler(self, enabled):
        """
        enable(true)/disable(false) the distributed scheduler

        Args:distributed_scheduler_enabled
            enabled (bool): to enable to disable.

        Raises:
            ValueError: value is not boolean.
        """
        self.check_context_handle()
        if not isinstance(enabled, bool):
            raise TypeError('enable_all_reduce_fusion is invalid type')

        self._context_handle.set_enable_distributed_scheduler(enabled)


def scheduler_context():
    global _scheduler_context
    if _scheduler_context is None:
        _scheduler_context = _SchedulerContext()
    return _scheduler_context


_get_scheduler_context_func_map = {
    "distributed_scheduler_enabled": scheduler_context().enable_distributed_scheduler
}


def _set_scheduler_context(**kwargs):
    for key, value in kwargs.items():
        if key not in _get_scheduler_context_func_map:
            raise ValueError("Set context keyword %s is not recognized!" % key)
        set_func = _get_scheduler_context_func_map[key]
        set_func(value)
