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
"""
The module DbgServices provides offline debugger APIs.
"""

import _c_dbg_services as cds
from mi_validators import check_init, check_initialize, check_add_watchpoint, check_remove_watchpoint, check_check_watchpoints, check_read_tensors, check_initialize_done, check_tensor_info_init, check_tensor_data_init, check_watchpoint_hit_init, check_parameter_init


def get_version():
    # Function to return dbgServices version.
    return cds.DbgServices(False).GetVersion()

class DbgLogger:
    def __init__(self, verbose):
        self.verbose = verbose
    def __call__(self, *logs):
        if self.verbose == True:
            print(logs)

# Init a logger instance
log = DbgLogger(False)

class DbgServices():
    """
    DbgServices.

    Args:
        dump_file_path (str): dir where the dump files are saved.

    Raises:
        RuntimeError: dump_file_path is not valid.

    Examples:
        >>> 
    """

    @check_init
    def __init__(self, dump_file_path, verbose=False):
        log.verbose = verbose
        log("in Python __init__, file path is ", dump_file_path)
        self.dump_file_path = dump_file_path
        self.dbg_instance = cds.DbgServices(verbose)
        self.version = self.dbg_instance.GetVersion()
        self.verbose = verbose
        self.initialized = False

    @check_initialize
    def initialize(self, is_sync_mode=True):
        log("in Python Initialize dump_file_path ", self.dump_file_path)
        self.initialized = True        
        return self.dbg_instance.Initialize(self.dump_file_path, is_sync_mode)

    @check_initialize_done
    @check_add_watchpoint
    def add_watchpoint(self, id, watch_condition, check_node_list, parameter_list):
        log("in Python AddWatchpoint")
        parameter_list_inst = []
        for elem in parameter_list:
            parameter_list_inst.append(elem.instance)
        return self.dbg_instance.AddWatchpoint(id, watch_condition, check_node_list, parameter_list_inst)

    @check_initialize_done
    @check_remove_watchpoint
    def remove_watchpoint(self, id):
        log("in Python RemoveWatchpoint id ", id)
        return self.dbg_instance.RemoveWatchpoint(id)

    @check_initialize_done
    @check_check_watchpoints
    def check_watchpoints(self, iteration):
        log("in Python CheckWatchpoints iteration ", iteration)
        watchpoint_list = self.dbg_instance.CheckWatchpoints(iteration)
        watchpoint_hit_list = []
        for watchpoint in watchpoint_list:
            name = watchpoint.get_name()
            slot = watchpoint.get_slot()
            condition = watchpoint.get_condition()
            watchpoint_id = watchpoint.get_watchpoint_id()
            parametes = watchpoint.get_parameters()
            error_code = watchpoint.get_error_code()
            device_id = watchpoint.get_device_id()
            param_list = []
            for param in parametes:
                p_name = param.get_name()
                disabled = param.get_disabled()
                value = param.get_value()
                hit = param.get_hit()
                actual_value = param.get_actual_value()
                param_list.append(Parameter(p_name, disabled, value, hit, actual_value))
            watchpoint_hit_list.append(WatchpointHit(name, slot, condition, watchpoint_id, param_list, error_code, device_id))        
        return watchpoint_hit_list

    @check_initialize_done
    @check_read_tensors
    def read_tensors(self, info):
        log("in Python ReadTensors info ", info)
        info_list_inst = []
        for elem in info:
            log("in Python ReadTensors info ", info)
            info_list_inst.append(elem.instance)
        tensor_data_list = self.dbg_instance.ReadTensors(info_list_inst)
        tensor_data_list_ret = []
        for elem in tensor_data_list:
            if elem.get_data_size() == 0:
                tensor_data = TensorData(b'', elem.get_data_size(), elem.get_dtype(), elem.get_shape())
            else:
                tensor_data = TensorData(elem.get_data_ptr(), elem.get_data_size(), elem.get_dtype(), elem.get_shape())
            tensor_data_list_ret.append(tensor_data)
        return tensor_data_list_ret

class TensorInfo():
    @check_tensor_info_init
    def __init__(self, node_name, slot, iteration, device_id, is_parameter):
        self.instance = cds.tensor_info(node_name, slot, iteration, device_id, is_parameter)

    @property
    def node_name(self):
        return self.instance.get_node_name()

    @property
    def slot(self):
        return self.instance.get_slot()

    @property
    def iteration(self):
        return self.instance.get_iteration()

    @property
    def device_id(self):
        return self.instance.get_device_id()

    @property
    def is_parameter(self):
        return self.instance.get_is_parameter()

class TensorData():
    @check_tensor_data_init
    def __init__(self, data_ptr, data_size, dtype, shape):
        self.instance = cds.tensor_data(data_ptr, data_size, dtype, shape)

    @property
    def data_ptr(self):
        return self.instance.get_data_ptr()

    @property
    def data_size(self):
        return self.instance.get_data_size()

    @property
    def dtype(self):
        return self.instance.get_dtype()

    @property
    def shape(self):
        return self.instance.get_shape()

class WatchpointHit():
    @check_watchpoint_hit_init
    def __init__(self, name, slot, condition, watchpoint_id, parameters, error_code, device_id):
        parameter_list_inst = []
        for elem in parameters:
            parameter_list_inst.append(elem.instance)
        self.instance = cds.watchpoint_hit(name, slot, condition, watchpoint_id, parameter_list_inst, error_code, device_id)

    @property
    def name(self):
        return self.instance.get_name()

    @property
    def slot(self):
        return self.instance.get_slot()

    @property
    def condition(self):
        return self.instance.get_condition()

    @property
    def watchpoint_id(self):
        return self.instance.get_watchpoint_id()

    @property
    def parameters(self):
        params = self.instance.get_parameters()
        param_list = []
        for elem in params:
            tmp = Parameter(elem.get_name(), elem.get_disabled(), elem.get_value(), elem.get_hit(), elem.get_actual_value())
            param_list.append(tmp)
        return param_list

    @property
    def error_code(self):
        return self.instance.get_error_code()

    @property
    def device_id(self):
        return self.instance.get_device_id()

class Parameter():
    @check_parameter_init
    def __init__(self, name, disabled, value, hit=False, actual_value=0.0):
        self.instance = cds.parameter(name, disabled, value, hit, actual_value)

    @property
    def name(self):
        return self.instance.get_name()

    @property
    def disabled(self):
        return self.instance.get_disabled()

    @property
    def value(self):
        return self.instance.get_value()

    @property
    def hit(self):
        return self.instance.get_hit()

    @property
    def actual_value(self):
        return self.instance.get_actual_value()
