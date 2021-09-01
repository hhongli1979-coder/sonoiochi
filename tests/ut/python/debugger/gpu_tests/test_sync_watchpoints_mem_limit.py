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
Watchpoints with memory restriction test script for offline debugger APIs.
"""

import shutil
import numpy as np
import mindspore.offline_debug.dbg_services as d
from dump_test_utils import compare_actual_with_expected, build_dump_structure

GENERATE_GOLDEN = False
test_name = "sync_watchpoints_mem_limit"


def test_sync_trans_false_watchpoints_mem_limit():
    """
    Test check watchpoints with 1MB memory limit. Any oversized tensor won't be able
    to read in memory for watchpoint checking and it returns error code 8.
    """

    if GENERATE_GOLDEN:
        f_write = open(test_name + ".expected", "w")
    else:
        f_write = open(test_name + ".actual", "w")

    name1 = "Conv2D.Conv2D-op369.0.0."
    tensor1 = np.zeros((512, 512), np.float32) # >1MB, cannot read
    info1 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-AlexNet/conv1-Conv2d/Conv2D-op369",
                         slot=1, iteration=2, rank_id=0, root_graph_id=0, is_output=False)

    name2 = "Parameter.fc2.bias.0.0."
    tensor2 = np.ones((256, 256), np.float32)
    info2 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-AlexNet/fc3-Dense/Parameter[6]_11/fc2.bias",
                         slot=0, iteration=2, rank_id=0, root_graph_id=0, is_output=True)

    name3 = "Add.Add-op3.0.0."
    tensor3 = np.zeros((256, 256), np.float32)
    info3 = d.TensorInfo(node_name="Default/Add-op4",
                         slot=1, iteration=3, rank_id=0, root_graph_id=0, is_output=False)

    tensor_info = [info1, info2, info3]
    tensor_name = [name1, name2, name3]
    tensor_list = [tensor1, tensor2, tensor3]

    temp_dir = build_dump_structure(tensor_name, tensor_list, "alexnet", tensor_info)

    debugger_backend = d.DbgServices(dump_file_path=temp_dir)

    _ = debugger_backend.initialize(net_name="alexnet", is_sync_mode=True, max_mem_usage=1)
    # NOTES:
    # -> watch_condition=6 is MIN_LT

    param1 = d.Parameter(name="param", disabled=False, value=10.0)
    # test 1: expects to get hit but tensor oversized and failed to read, got error code 8
    _ = debugger_backend.add_watchpoint(watchpoint_id=1, watch_condition=6,
                                        check_node_list={"Default/network-WithLossCell/_backbone-AlexNet/conv1-Conv2d/"
                                                         "Conv2D-op369":
                                                         {"rank_id": [0], "root_graph_id": [0], "is_output": False
                                                          }}, parameter_list=[param1])
    watchpoint_hits_test_1 = debugger_backend.check_watchpoints(iteration=2)
    if len(watchpoint_hits_test_1) != 1:
        f_write.write(
            "ERROR -> test 1: watchpoint set but not hit just once.\n")
    print_watchpoint_hits(watchpoint_hits_test_1, 1, f_write)
    _ = debugger_backend.remove_watchpoint(watchpoint_id=1)

    # test 2: watchpoint set and hit (watch_condition=6)
    _ = debugger_backend.add_watchpoint(watchpoint_id=2, watch_condition=6,
                                        check_node_list={"Default/network-WithLossCell/_backbone-AlexNet/fc3-Dense/"
                                                         "Parameter[6]_11/fc2.bias":
                                                         {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                          }}, parameter_list=[param1])
    watchpoint_hits_test_2 = debugger_backend.check_watchpoints(iteration=2)
    if len(watchpoint_hits_test_2) != 1:
        f_write.write(
            "ERROR -> test 2: watchpoint set but not hit just once.\n")
    print_watchpoint_hits(watchpoint_hits_test_2, 2, f_write)
    _ = debugger_backend.remove_watchpoint(watchpoint_id=2)

    # test 2: evict outdated tensor in cache, watchpoint set and hit (watch_condition=6)
    _ = debugger_backend.add_watchpoint(watchpoint_id=3, watch_condition=6,
                                        check_node_list={"Default/Add-op3":
                                                         {"rank_id": [0], "root_graph_id": [0], "is_output": False
                                                          }}, parameter_list=[param1])
    watchpoint_hits_test_3 = debugger_backend.check_watchpoints(iteration=3)
    if len(watchpoint_hits_test_3) != 1:
        f_write.write(
            "ERROR -> test 3: watchpoint set but not hit just once.\n")
    print_watchpoint_hits(watchpoint_hits_test_3, 3, f_write)

    f_write.close()
    shutil.rmtree(temp_dir)
    if not GENERATE_GOLDEN:
        assert compare_actual_with_expected(test_name)


def print_watchpoint_hits(watchpoint_hits, test_id, f_write):
    """Print watchpoint hits."""
    for x, _ in enumerate(watchpoint_hits):
        f_write.write(
            "-----------------------------------------------------------\n")
        f_write.write("watchpoint_hit for test_%u attributes:" %
                      test_id + "\n")
        f_write.write("name =  " + watchpoint_hits[x].name + "\n")
        f_write.write("slot =  " + str(watchpoint_hits[x].slot) + "\n")
        f_write.write("condition =  " +
                      str(watchpoint_hits[x].condition) + "\n")
        f_write.write("watchpoint_id =  " +
                      str(watchpoint_hits[x].watchpoint_id) + "\n")
        for p, _ in enumerate(watchpoint_hits[x].parameters):
            f_write.write("parameter  " + str(p) + "  name =  " +
                          watchpoint_hits[x].parameters[p].name + "\n")
            f_write.write("parameter  " + str(p) + "  disabled =  " +
                          str(watchpoint_hits[x].parameters[p].disabled) + "\n")
            f_write.write("parameter  " + str(p) + "  value =  " +
                          str(watchpoint_hits[x].parameters[p].value) + "\n")
            f_write.write("parameter  " + str(p) + "  hit =  " +
                          str(watchpoint_hits[x].parameters[p].hit) + "\n")
            f_write.write("parameter  " + str(p) + "  actual_value =  " +
                          str(watchpoint_hits[x].parameters[p].actual_value) + "\n")
        f_write.write("error code =  " +
                      str(watchpoint_hits[x].error_code) + "\n")
        f_write.write("rank_id =  " +
                      str(watchpoint_hits[x].rank_id) + "\n")
        f_write.write("root_graph_id =  " +
                      str(watchpoint_hits[x].root_graph_id) + "\n")


if __name__ == "__main__":
    test_sync_trans_false_watchpoints_mem_limit()
