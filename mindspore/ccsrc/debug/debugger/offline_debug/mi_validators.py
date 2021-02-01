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
"""Validators for Offline Debugger APIs.
"""
from functools import wraps
from mi_validator_helpers import parse_user_args, type_check, check_dir, type_check_list
import _c_dbg_services as d

def check_init(method):
    """Wrapper method to check the parameters of DbgServices Initialize."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [dump_file_path], _ = parse_user_args(method, *args, **kwargs)

        type_check(dump_file_path, (str,), "dump_file_path")
        check_dir(dump_file_path)

        return method(self, *args, **kwargs)

    return new_method

def check_add_watchpoint(method):
    """Wrapper method to check the parameters of DbgServices AddWatchpoint."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [id, watch_condition, check_node_list, parameter_list], _ = parse_user_args(method, *args, **kwargs)

        type_check(id, (int,), "id")
        type_check(watch_condition, (dict,), "watch_condition")
        for node_name, device_ids in watch_condition.items():
             type_check(node_name, (str,), "node_name")
             type_check_list(device_ids, (int,), "device_ids")
        type_check_list(check_node_list, (tuple,), "check_node_list")
        for elem in check_node_list:
            type_check(elem[0], (str,), "check_node_list")
            type_check(elem[1], (bool,), "check_node_list")

        return method(self, *args, **kwargs)

    return new_method

def check_remove_watchpoint(method):
    """Wrapper method to check the parameters of DbgServices RemoveWatchpoint."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [id], _ = parse_user_args(method, *args, **kwargs)

        type_check(id, (int,), "id")

        return method(self, *args, **kwargs)

    return new_method

def check_check_watchpoints(method):
    """Wrapper method to check the parameters of DbgServices CheckWatchpoint."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [iteration], _ = parse_user_args(method, *args, **kwargs)

        type_check(iteration, (int,), "iteration")

        return method(self, *args, **kwargs)

    return new_method

def check_read_tensors(method):
    """Wrapper method to check the parameters of DbgServices ReadTensors."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [info], _ = parse_user_args(method, *args, **kwargs)

        return method(self, *args, **kwargs)

    return new_method

def check_initialize_done(method):
    """Wrapper method to check if initlize is done for DbgServices."""

    @wraps(method)
    def new_method(self, *args, **kwargs):

        if self.initialized == False:
            raise RuntimeError("Inilize should be called before any other methods of DbgServices!")
        return method(self, *args, **kwargs)

    return new_method

def check_tensor_info_init(method):
    """Wrapper method to check the parameters of DbgServices TensorInfo init."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [node_name, slot, iteration, device_id, is_parameter], _ = parse_user_args(method, *args, **kwargs)
        type_check(node_name, (str,), "node_name")
        type_check(slot, (int,), "slot")
        type_check(iteration, (int,), "iteration")
        type_check(device_id, (int,), "device_id")
        type_check(is_parameter, (bool,), "is_parameter")

        return method(self, *args, **kwargs)

    return new_method

def check_tensor_data_init(method):
    """Wrapper method to check the parameters of DbgServices TensorData init."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [data_ptr, data_size, dtype, shape], _ = parse_user_args(method, *args, **kwargs)
        type_check(data_ptr, (str,), "data_ptr")
        type_check(data_size, (int,), "data_size")
        type_check(dtype, (int,), "dtype")
        type_check_list(shape, (int,), "shape")

        return method(self, *args, **kwargs)

    return new_method

def check_watchpoint_hit_init(method):
    """Wrapper method to check the parameters of DbgServices WatchpointHit init."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [name, slot, condition, watchpoint_id, parameters, error_code, device_id], _ = parse_user_args(method, *args, **kwargs)
        type_check(slot, (int,), "slot")
        type_check(condition, (int,), "condition")
        type_check(watchpoint_id, (int,), "watchpoint_id")
        type_check(error_code, (int,), "error_code")
        type_check(device_id, (int,), "device_id")

        return method(self, *args, **kwargs)

    return new_method

def check_parameter_init(method):
    """Wrapper method to check the parameters of DbgServices Parameter init."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [name, disabled, value, hit, actual_value], _ = parse_user_args(method, *args, **kwargs)
        type_check(name, (str,), "name")
        type_check(disabled, (bool,), "disabled")
        type_check(value, (float,), "value")
        type_check(hit, (bool,), "hit")
        type_check(actual_value, (float,), "actual_value")

        return method(self, *args, **kwargs)

    return new_method
