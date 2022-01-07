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
DeepLocalize Watchpoints test script for offline debugger APIs.
"""

import os
import json
import shutil
import numpy as np
import pytest
import mindspore.offline_debug.dbg_services as d
from dump_test_utils import build_dump_structure
from tests.security_utils import security_off_wrap


class TestOfflineDeepLocalizeWatchpoints:
    """Test watchpoint for offline debugger."""
    GENERATE_GOLDEN = False
    test_name = "deeplocalize_watchpoints"
    watchpoint_hits_json = []
    temp_dir = ''

    @classmethod
    def setup_class(cls):
        """Init setup for offline deeplocalize watchpoints test"""
        name_loss = "SparseSoftmaxCrossEntropyWithLogits.SparseSoftmaxCrossEntropyWithLogits-op93.0.0."
        tensor1 = np.array([2.3025224208831787], np.float32)
        info1 = d.TensorInfo(node_name="Default/network-WithLossCell/_loss_fn-SoftmaxCrossEntropyWithLogits/SparseSoftmaxCrossEntropyWithLogits-op93",
                            slot=0, iteration=2, rank_id=0, root_graph_id=0, is_output=True)

        tensor2 = np.array([2.302396774291992], np.float32)
        info2 = d.TensorInfo(node_name="Default/network-WithLossCell/_loss_fn-SoftmaxCrossEntropyWithLogits/SparseSoftmaxCrossEntropyWithLogits-op93",
                            slot=0, iteration=3, rank_id=0, root_graph_id=0, is_output=True)

        tensor3 = np.array([2.302396774291992], np.float32)
        info3 = d.TensorInfo(node_name="Default/network-WithLossCell/_loss_fn-SoftmaxCrossEntropyWithLogits/SparseSoftmaxCrossEntropyWithLogits-op93",
                            slot=0, iteration=4, rank_id=0, root_graph_id=0, is_output=True)

        name_bias = "Parameter.fc3.bias.0.0."
        tensor4 = np.array([0.0002500207, 0.0002500197, 0.0005625397, -0.0003749635, -0.0003750102, 
                            -0.0003750201, 0.0005624102, -0.0003749324, 0.0002499550, -0.0003750190], np.float32)
        info4 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/Parameter[6]_6/fc3.bias",
                            slot=0, iteration=1, rank_id=0, root_graph_id=0, is_output=True)

        info5 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/Parameter[6]_6/fc3.bias",
                            slot=0, iteration=2, rank_id=0, root_graph_id=0, is_output=True)

        info6 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/Parameter[6]_6/fc3.bias",
                            slot=0, iteration=3, rank_id=0, root_graph_id=0, is_output=True)
        
        tensor7 = np.array([0.0004123065, 0.0007248065, 0.0010057993, -0.010870127, -0.0007746415,
                            -0.0010871878, 0.0016304131, 0.0001630809, 0.0004121163, -0.0013996805], np.float32)
        info7 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/Parameter[6]_6/fc3.bias",
                            slot=0, iteration=4, rank_id=0, root_graph_id=0, is_output=True)
        
        info8 = d.TensorInfo(node_name="Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/Parameter[6]_6/fc3.bias",
                            slot=0, iteration=5, rank_id=0, root_graph_id=0, is_output=True)


        tensor_info = [info1, info2, info3, info4, info5, info6, info7, info8]
        tensor_name = [name_loss, name_loss, name_loss, name_bias, name_bias, name_bias, name_bias, name_bias]
        tensor_list = [tensor1, tensor2, tensor3, tensor4, tensor4, tensor4, tensor7, tensor7]
        cls.temp_dir = build_dump_structure(tensor_name, tensor_list, "lenet", tensor_info)

    @classmethod
    def teardown_class(cls):
        shutil.rmtree(cls.temp_dir)

    @security_off_wrap
    def test_sync_frequent_value_hit(self):
        # watchpoint 1 and 2 set and hit (watch_condition=23), then removed
        debugger_backend = d.DbgServices(dump_file_path=self.temp_dir)
        _ = debugger_backend.initialize(net_name="lenet", is_sync_mode=True)
        param_trigger_percentage = d.Parameter(name="trigger_percentage_ge", disabled=False, value=50.0)
        param_mean_val_eq = d.Parameter(name="mean_val_eq", disabled=True, value=0.0)
        param_mean_val_lt = d.Parameter(name="mean_val_lt", disabled=True, value=0.0)
        param_mean_val_gt = d.Parameter(name="mean_val_gt", disabled=False, value=1.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=1, watch_condition=23,
                                            check_node_list={"Default/network-WithLossCell/_loss_fn-SoftmaxCrossEntropyWithLogits/"
                                                                "SparseSoftmaxCrossEntropyWithLogits-op93":
                                                            {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                            }}, parameter_list=[param_trigger_percentage, param_mean_val_eq,
                                                                                param_mean_val_lt, param_mean_val_gt])

        param_trigger_percentage = d.Parameter(name="trigger_percentage_ge", disabled=False, value=40.0)
        param_mean_val_eq = d.Parameter(name="mean_val_eq", disabled=True, value=0.0)
        param_mean_val_lt = d.Parameter(name="mean_val_lt", disabled=False, value=3.0)
        param_mean_val_gt = d.Parameter(name="mean_val_gt", disabled=True, value=0.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=2, watch_condition=23,
                                            check_node_list={"Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/"
                                                            "Parameter[6]_6/fc3.bias":
                                                            {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                            }}, parameter_list=[param_trigger_percentage, param_mean_val_eq,
                                                                                param_mean_val_lt, param_mean_val_gt])
        # wp 2 hit, then removed
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=1)
        assert len(watchpoint_hits_test) == 1
        if self.GENERATE_GOLDEN:
            self.print_watchpoint_hits(watchpoint_hits_test, 0, True)
        else:
            self.compare_expect_actual_result(watchpoint_hits_test, 0)
        _ = debugger_backend.remove_watchpoint(watchpoint_id=2)
        # wp 1 hit, then removed
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=2)
        assert len(watchpoint_hits_test) == 1
        if self.GENERATE_GOLDEN:
            self.print_watchpoint_hits(watchpoint_hits_test, 1, True)
        else:
            self.compare_expect_actual_result(watchpoint_hits_test, 1)
        _ = debugger_backend.remove_watchpoint(watchpoint_id=1)
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=2)
        assert not watchpoint_hits_test

    @security_off_wrap
    def test_sync_not_changed_n_hit(self):
        # watchpoint 3 and 4 set and hit (watch_condition=22)
        debugger_backend = d.DbgServices(dump_file_path=self.temp_dir)
        _ = debugger_backend.initialize(net_name="lenet", is_sync_mode=True)
        param_num_iterations = d.Parameter(name="num_iterations", disabled=False, value=2.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=3, watch_condition=22,
                                        check_node_list={"Default/network-WithLossCell/_loss_fn-SoftmaxCrossEntropyWithLogits/"
                                                            "SparseSoftmaxCrossEntropyWithLogits-op93":
                                                         {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                          }}, parameter_list=[param_num_iterations])

        param_num_iterations = d.Parameter(name="num_iterations", disabled=False, value=3.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=4, watch_condition=22,
                                            check_node_list={"Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/"
                                                            "Parameter[6]_6/fc3.bias":
                                                            {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                            }}, parameter_list=[param_num_iterations])

        _ = debugger_backend.check_watchpoints(iteration=1)
        _ = debugger_backend.check_watchpoints(iteration=2)
        # wp 4 hit, then removed
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=3)
        assert len(watchpoint_hits_test) == 1
        if self.GENERATE_GOLDEN:
            self.print_watchpoint_hits(watchpoint_hits_test, 2, True)
        else:
            self.compare_expect_actual_result(watchpoint_hits_test, 2)
        _ = debugger_backend.remove_watchpoint(watchpoint_id=4)
        # wp 3 hit, then removed
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=4)
        assert len(watchpoint_hits_test) == 1
        if self.GENERATE_GOLDEN:
            self.print_watchpoint_hits(watchpoint_hits_test, 3, True)
        else:
            self.compare_expect_actual_result(watchpoint_hits_test, 3)
        _ = debugger_backend.remove_watchpoint(watchpoint_id=3)

    @security_off_wrap
    def test_sync_not_changed_n_not_hit(self):
        # watchpoint 5 set and not hit (watch_condition=22), then removed
        debugger_backend = d.DbgServices(dump_file_path=self.temp_dir)
        _ = debugger_backend.initialize(net_name="lenet", is_sync_mode=True)
        param_num_iterations = d.Parameter(name="num_iterations", disabled=False, value=4.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=5, watch_condition=22,
                                            check_node_list={"Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/"
                                                            "Parameter[6]_6/fc3.bias":
                                                            {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                            }}, parameter_list=[param_num_iterations])

        _ = debugger_backend.check_watchpoints(iteration=1)
        _ = debugger_backend.check_watchpoints(iteration=2)
        _ = debugger_backend.check_watchpoints(iteration=3)
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=4)
        assert not watchpoint_hits_test
        _ = debugger_backend.remove_watchpoint(watchpoint_id=5)

        # wp 6 set and not hit 
        param_num_iterations = d.Parameter(name="num_iterations", disabled=False, value=2.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=6, watch_condition=22,
                                            check_node_list={"Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/"
                                                            "Parameter[6]_6/fc3.bias":
                                                            {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                            }}, parameter_list=[param_num_iterations])
        
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=5)
        assert not watchpoint_hits_test

    @security_off_wrap
    def test_sync_step_jump(self):
        # watchpoint 6 set and hit (watch_condition=23)
        debugger_backend = d.DbgServices(dump_file_path=self.temp_dir)
        _ = debugger_backend.initialize(net_name="lenet", is_sync_mode=True)
        param_trigger_percentage = d.Parameter(name="trigger_percentage_ge", disabled=False, value=40.0)
        param_mean_val_eq = d.Parameter(name="mean_val_eq", disabled=True, value=0.0)
        param_mean_val_lt = d.Parameter(name="mean_val_lt", disabled=False, value=3.0)
        param_mean_val_gt = d.Parameter(name="mean_val_gt", disabled=True, value=0.0)
        _ = debugger_backend.add_watchpoint(watchpoint_id=6, watch_condition=23,
                                            check_node_list={"Default/network-WithLossCell/_backbone-LeNet5/fc3-Dense/"
                                                            "Parameter[6]_6/fc3.bias":
                                                            {"rank_id": [0], "root_graph_id": [0], "is_output": True
                                                            }}, parameter_list=[param_trigger_percentage, param_mean_val_eq,
                                                                                param_mean_val_lt, param_mean_val_gt])
        # wp 6 hit
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=1)
        assert len(watchpoint_hits_test) == 1
        #jumping to step 3, error 64 generated
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=3)
        assert len(watchpoint_hits_test) == 1
        assert watchpoint_hits_test[0].error_code == 64
        #jumping to step 2, no error
        watchpoint_hits_test = debugger_backend.check_watchpoints(iteration=2)
        assert len(watchpoint_hits_test) == 1
        assert watchpoint_hits_test[0].error_code == 0
        
    def compare_expect_actual_result(self, watchpoint_hits_list, test_index):
        """Compare actual result with golden file."""
        golden_file = os.path.realpath(os.path.join("../data/dump/gpu_dumps/golden/",
                                                    self.test_name + "_expected.json"))
        with open(golden_file) as f:
            expected_list = json.load(f)
            for x, watchpoint_hits in enumerate(watchpoint_hits_list):
                test_id = "watchpoint_hit" + str(test_index+x+1)
                info = expected_list[x+test_index][test_id]
                assert watchpoint_hits.name == info['name']
                assert watchpoint_hits.slot == info['slot']
                assert watchpoint_hits.condition == info['condition']
                assert watchpoint_hits.watchpoint_id == info['watchpoint_id']
                assert watchpoint_hits.error_code == info['error_code']
                assert watchpoint_hits.rank_id == info['rank_id']
                assert watchpoint_hits.root_graph_id == info['root_graph_id']
                for p, _ in enumerate(watchpoint_hits.parameters):
                    parameter = "parameter" + str(p)
                    assert watchpoint_hits.parameters[p].name == info['paremeter'][p][parameter]['name']
                    assert watchpoint_hits.parameters[p].disabled == info['paremeter'][p][parameter]['disabled']
                    assert watchpoint_hits.parameters[p].value == info['paremeter'][p][parameter]['value']
                    assert watchpoint_hits.parameters[p].hit == info['paremeter'][p][parameter]['hit']
                    assert watchpoint_hits.parameters[p].actual_value == info['paremeter'][p][parameter]['actual_value']

    def print_watchpoint_hits(self, watchpoint_hits_list, test_index, is_print):
        """Print watchpoint hits."""
        print("print_watchpoint_hits")
        for x, watchpoint_hits in enumerate(watchpoint_hits_list):
            parameter_json = []
            for p, _ in enumerate(watchpoint_hits.parameters):
                parameter = "parameter" + str(p)
                parameter_json.append({
                    parameter: {
                        'name': watchpoint_hits.parameters[p].name,
                        'disabled': watchpoint_hits.parameters[p].disabled,
                        'value': watchpoint_hits.parameters[p].value,
                        'hit': watchpoint_hits.parameters[p].hit,
                        'actual_value': watchpoint_hits.parameters[p].actual_value
                    }
                })
            watchpoint_hit = "watchpoint_hit" + str(test_index+x+1)
            self.watchpoint_hits_json.append({
                watchpoint_hit: {
                    'name': watchpoint_hits.name,
                    'slot': watchpoint_hits.slot,
                    'condition': watchpoint_hits.condition,
                    'watchpoint_id': watchpoint_hits.watchpoint_id,
                    'paremeter': parameter_json,
                    'error_code': watchpoint_hits.error_code,
                    'rank_id': watchpoint_hits.rank_id,
                    'root_graph_id': watchpoint_hits.root_graph_id
                }
            })
        if is_print:
            with open(self.test_name + "_expected.json", "w") as dump_f:
                json.dump(self.watchpoint_hits_json, dump_f, indent=4, separators=(',', ': '))
