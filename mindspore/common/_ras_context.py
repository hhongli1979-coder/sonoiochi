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
"""
The _ras_context of ras, ras is an abbreviation of Reliability Availability and Serviceability,
and is a more general name in the industry,
context parameters related to minspore debugging function.
"""
import os
import threading
from mindspore._c_expression import MSContext
from mindspore._checkparam import args_type_check
from mindspore import log as logger


def _make_directory(path):
    """Make directory."""
    real_path = None
    if path is None or not isinstance(path, str) or path.strip() == "":
        raise ValueError(f"Input path `{path}` is invalid type")

    # convert the relative paths
    path = os.path.realpath(path)
    logger.debug("The absolute path is %r", path)

    # check whether the path is already existed and has written permissions
    if os.path.exists(path):
        real_path = path
    else:
        # All exceptions need to be caught because create directory maybe have some limit(permissions)
        logger.debug("The directory(%s) doesn't exist, will create it", path)
        try:
            os.makedirs(path)
            real_path = path
        except PermissionError as e:
            logger.error(
                f"No write permission on the directory `{path}, error = {e}")
            raise ValueError(f"No write permission on the directory `{path}`.")
    return real_path


class _RasContext:
    """
    _Reliability_Availability_Serviceability Context is the environment in which operations are executed

    Note:
        Create a context through instantiating Context object is not recommended.
        Should use _Ras_context() to get the context since Context is singleton.
    """
    _instance = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._context_handle = MSContext.get_instance()

    def __new__(cls):
        if cls._instance is None:
            cls._instance_lock.acquire()
            cls._instance = object.__new__(cls)
            cls._instance_lock.release()
        return cls._instance


    @property
    def save_graphs(self):
        return self._context_handle.get_save_graphs_flag()

    @save_graphs.setter
    def save_graphs(self, save_graphs_flag):
        self._context_handle.set_save_graphs_flag(save_graphs_flag)

    @property
    def save_graphs_path(self):
        return self._context_handle.get_save_graphs_path()

    @save_graphs_path.setter
    def save_graphs_path(self, save_graphs_path):
        self._context_handle.set_save_graphs_path(_make_directory(save_graphs_path))

    @property
    def enable_dump(self):
        return self._context_handle.get_enable_dump()

    @enable_dump.setter
    def enable_dump(self, enable_dump):
        self._context_handle.set_enable_dump(enable_dump)

    @property
    def save_dump_path(self):
        return self._context_handle.get_save_dump_path()

    @save_dump_path.setter
    def save_dump_path(self, save_dump_path):
        self._context_handle.set_save_dump_path(save_dump_path)

    @property
    def enable_profiling(self):
        return self._context_handle.get_enable_profiling()

    @enable_profiling.setter
    def enable_profiling(self, flag):
        self._context_handle.set_enable_profiling(flag)

    @property
    def profiling_options(self):
        return self._context_handle.get_profiling_options()

    @profiling_options.setter
    def profiling_options(self, option):
        options = ["training_trace", "task_trace", "task_trace:training_trace", "training_trace:task_trace", "op_trace"]
        if option not in options:
            raise ValueError("Profiling options must be in 'training_trace' 'task_trace' "
                             "'task_trace:training_trace' 'training_trace:task_trace' or 'op_trace'.")
        self._context_handle.set_profiling_options(option)

    @property
    def print_file_path(self):
        return None

    @print_file_path.setter
    def print_file_path(self, file):
        self._context_handle.set_print_file_path(file)

_ras_k_context = None

def _ras_context():
    """
    Get the global _Reliability_Availability_and_Serviceability_context, if it is not created, create a new one.
    Returns:
        _Reliability_Availability_and_Serviceability_Context, the global ras context.
    """
    global _ras_k_context
    if _ras_k_context is None:
        _ras_k_context = _RasContext()
    return _ras_k_context


@args_type_check(save_graphs=bool, save_graphs_path=str, enable_dump=bool,
                 save_dump_path=str, enable_profiling=bool, profiling_options=str, print_file_path=str)
def _set_ras_context(**kwargs):
    for key, value in kwargs.items():
        if not hasattr(_ras_context(), key):
            raise ValueError("Set ras context keyword %s is not recognized!" % key)
        setattr(_ras_context(), key, value)


def _get_ras_context(attr_key):
    """
    Get Reliability Availability and Serviceability context attribute value according to the key.

    Args:
        attr_key (str): The key of the attribute.

    Returns:
        Return attribute value according to the key.

    Raises:
        ValueError: If input key is not attribute in ras context.
    """
    if not hasattr(_ras_context(), attr_key):
        raise ValueError("Get ras context keyword %s is not recognized!" % attr_key)
    return getattr(_ras_context(), attr_key)
