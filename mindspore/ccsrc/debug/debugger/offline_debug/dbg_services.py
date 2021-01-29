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
from mi_validators import check_init, check_add_watchpoint, check_remove_watchpoint, check_check_watchpoints, check_read_tensors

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
    def __init__(self, dump_file_path):
        self.dump_file_path = dump_file_path
        print("in Python __init__, file path is ", dump_file_path)
        self.dbg_instance = cds.DbgServices()
        self.version = self.dbg_instance.GetVersion();

    def initialize(self):
        print("in Python Initialize dump_file_path ", self.dump_file_path)
        return self.dbg_instance.Initialize(self.dump_file_path)

    @check_add_watchpoint
    def add_watchpoint(self, id, watch_condition, check_node_list, parameter_list):
        print("in Python AddWatchpoint")
        return self.dbg_instance.AddWatchpoint(id, watch_condition, check_node_list, parameter_list)

    @check_remove_watchpoint
    def remove_watchpoint(self, id):
        print("in Python RemoveWatchpoint id ", id)
        return self.dbg_instance.RemoveWatchpoint(id)

    @check_check_watchpoints
    def check_watchpoints(self, iteration):
        print("in Python CheckWatchpoints iteration ", iteration)
        return self.dbg_instance.CheckWatchpoints(iteration)

    @check_read_tensors
    def read_tensors(self, info):
        print("in Python ReadTensors info ", info)
        return self.dbg_instance.ReadTensors(info)

class TensorInfo():
    def __init__(self, node_name, slot, iteration, device_id):
        self.instance = cds.tensor_info(node_name, slot, iteration, device_id)

class TensorData():
    def __init__(self, data_ptr, data_size, dtype, shape):
        self.instance = cds.tensor_data(data_ptr, data_size, dtype, shape)

class WatchpointHit():
    def __init__(self, name, slot, condition, watchpoint_id, parameters, error_code, device_id):
        self.instance = cds.watchpoint_hit(name, slot, condition, watchpoint_id, parameters, error_code, device_id)

class Parameter():
    def __init__(self, name, disabled, value, hit, actual_value):
        self.instance = cds.parameter(name, disabled, value, hit, actual_value)
