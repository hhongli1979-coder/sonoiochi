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
Test script for module DbgServices provides offline debugger APIs.
"""

import dbg_services as d
import numpy as np

a = d.DbgServices("/home/jtzanaka/e2e_dumpfiles_reduced/dump_20210128", verbose=True)
print("Debug Services Version is ", a.version)

ret = a.initialize(net_name="Network Name goes here!", is_sync_mode=True)
print(ret)

param1 = d.Parameter("param", False, 0.0, False, 0.0)
param2 = d.Parameter("param", False, -1000.0, False, 0.0)

#ret = a.add_watchpoint(1, 6, {"Default/network-WithLossCell/_backbone-AlexNet/conv3-Conv2d/Conv2D-op107":
#                              {"device_id": [5], "is_parameter": False}}, [param1])
#ret = a.add_watchpoint(1, 6, {"Default/network-WithLossCell/_backbone-AlexNet/conv2-Conv2d/conv2.bias":
#                              {"device_id": [5], "is_parameter": True}}, [param1])
#ret = a.add_watchpoint(1, 6, {"node1" : {"device_id": [1, 2], "is_parameter": False}, "node2":
#                              {"device_id": [4, 5], "is_parameter": True}}, [param1, param2])
ret = a.add_watchpoint(1, 6, {"Default/network-WithLossCell/_backbone-AlexNet/conv2-Conv2d/conv2.bias":
                              {"device_id": [5], "root_graph_id": [1], "is_parameter": True}}, [param1])

print(ret)

watchpoint_hit_1 = a.check_watchpoints(8)
print(watchpoint_hit_1)

ret = a.remove_watchpoint(1)
print(ret)

#ret = a.add_watchpoint(1, 6, {"Default/network-WithLossCell/_backbone-AlexNet/conv3-Conv2d/Conv2D-op107":
#                              {"device_id": [5], "is_parameter": False}}, [param2])
ret = a.add_watchpoint(1, 6, {"Default/network-WithLossCell/_backbone-AlexNet/conv2-Conv2d/conv2.bias":
                              {"device_id": [5], "root_graph_id": [1], "is_parameter": True}}, [param2])
print(ret)

watchpoint_hit_2 = a.check_watchpoints(8)
print(watchpoint_hit_2)

info1 = d.TensorInfo("Default/network-WithLossCell/_backbone-AlexNet/conv2-Conv2d/conv2.bias", 0, 8, 5, 1, True)
#info1 = d.TensorInfo("conv2.bias", 0, 8, 5, True)

#info1 = d.TensorInfo("Default/network-WithLossCell/_backbone-AlexNet/conv3-Conv2d/Conv2D-op107", 0, 8, 5, False)
#info1 = d.TensorInfo("Default/network-WithLossCell/_backbone-AlexNet/conv2-Conv2d/BiasAdd-op109", 0, 8, 5, False)
#info1 = d.TensorInfo("Default/AllReduce-op795", 0, 8, 5, False)
info2 = d.TensorInfo("Default/network-WithLossCell/_backbone-AlexNet/conv3-Conv2d/Cast-op106", 0, 8, 5, 1, False)
ret = a.read_tensors([info1, info2])
print(ret)

#How to access members:

#create a TensorData object and print its attributes

print("info1 attributes: ")
print("node name ", info1.node_name)
print("slot ", info1.slot)
print("iteration ", info1.iteration)
print("device_id ", info1.device_id)
print("root_graph_id ", info1.root_graph_id)
print("is parameter ", info1.is_parameter)

print("info2 attributes: ")
print("node name ", info2.node_name)
print("slot ", info2.slot)
print("iteration ", info2.iteration)
print("device_id ", info2.device_id)
print("root_graph_id ", info2.root_graph_id)
print("is parameter ", info2.is_parameter)

tensor = ret[0]
print("TensorData_1 attributes: ")
print(np.frombuffer(tensor.data_ptr, np.uint8, tensor.data_size))
print("len(tensor.data_ptr) ", len(tensor.data_ptr))
print("data size ", tensor.data_size)
print("tensor dtype ", tensor.dtype)
print("tensor shape ", tensor.shape)

tensor = ret[1]
print("TensorData_2 attributes: ")
print(np.frombuffer(tensor.data_ptr, np.uint8, tensor.data_size))
print("len(tensor.data_ptr) ", len(tensor.data_ptr))
print("data size ", tensor.data_size)
print("tensor dtype ", tensor.dtype)
print("tensor shape ", tensor.shape)

print("parameter1 attributes: ")
print("name ", param1.name)
print("disabled ", param1.disabled)
print("value ", param1.value)
print("hit ", param1.hit)
print("actual value ", param1.actual_value)

#create a WatchpointHit object and print its attributes
#watchpoint_hit = d.WatchpointHit("hit1", 1, 2, 3, [param1, param2], 0, 1)
watchpoint_hit = watchpoint_hit_1[0]
print("Watchpoint hit attributes: ")
print("name ", watchpoint_hit.name)
print("slot ", watchpoint_hit.slot)
print("condition ", watchpoint_hit.condition)
print("watchpoint id ", watchpoint_hit.watchpoint_id)
print("parameter 1 name ", watchpoint_hit.parameters[0].name)
print("parameter 1 disabled ", watchpoint_hit.parameters[0].disabled)
print("parameter 1 value ", watchpoint_hit.parameters[0].value)
print("parameter 1 hit ", watchpoint_hit.parameters[0].hit)
print("parameter 1 actual_value ", watchpoint_hit.parameters[0].actual_value)
print("error code ", watchpoint_hit.error_code)
print("device id ", watchpoint_hit.device_id)
print("root_graph_id id ", watchpoint_hit.root_graph_id)

#test if python can create tensor data
tensor = d.TensorData(b'\xba\xd0\xba\xd0', 4, 0, [2, 2])
print("TensorData attributes: ")
print("data ptr ", tensor.data_ptr)
print("data size ", tensor.data_size)
print("tensor dtype ", tensor.dtype)
print("tensor shape ", tensor.shape)
