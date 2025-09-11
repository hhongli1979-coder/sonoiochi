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
import os
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel1():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel2():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel3():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel4():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel5():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel6():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel7():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel8():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel9():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel10():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel11():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel12():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel13():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel14():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel15():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel16():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel17():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel18():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel19():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel20():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel21():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel22():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel23():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel24():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel25():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel26():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel27():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel28():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel29():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel30():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel31():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel32():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel33():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel34():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel35():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel36():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel37():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel38():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel39():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel40():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel41():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel42():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel43():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel44():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel45():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel46():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel47():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel48():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel49():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel50():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel51():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel52():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel53():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel54():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel55():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel56():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel57():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel58():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel59():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel60():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel61():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel62():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel63():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel64():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel65():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel66():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel67():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel68():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel69():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel70():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel71():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel72():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel73():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel74():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel75():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel76():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel77():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel78():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel79():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel80():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel81():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel82():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel83():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel84():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel85():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel86():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel87():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel88():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel89():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel90():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel91():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel92():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel93():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel94():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel95():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel96():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel97():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel98():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel99():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_sit_optimizer_parallel100():
    '''
    Feature: Optimizer parallel.
    Description: Test optimizer parallel feature along with model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && export ASCEND_GLOBAL_LOG_LEVEL=1 && export ASCEND_SLOG_PRINT_TO_STDOUT=1 && "
                    "msrun --worker_num=4 --local_worker_num=4 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./sit_optimizer_parallel_logs pytest -s -v "
                    "optimizer_parallel.py::test_optimizer_parallel_auto_4p_6_parameter_same_strategy_1_1_2_1_momentum")
    assert ret == 0