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
def test_msrun_model_parallel_dp():
    '''
    Feature: Data parallel, strategy:((8,1),(1,1)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_8_1_1_1 pytest -s -v "
                    "model_parallel.py::test_parallel_dp_compare_context_autoparallel")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_1_1_1_2():
    '''
    Feature: Model parallel, strategy:((1,1),(1,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_1_1_1_2 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_1_1_1_2")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_1_1_1_4():
    '''
    Feature: Model parallel, strategy:((1,1),(1,4)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_1_1_1_4 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_1_1_1_4")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_1_1_1_8():
    '''
    Feature: Model parallel, strategy:((1,1),(1,8)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_1_1_1_8 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_1_1_1_8")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_1_8_8_1():
    '''
    Feature: Model parallel, strategy:((1,8),(8,1)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_1_8_8_1 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_1_8_8_1")
    assert ret == 0



@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_2_2_2_1():
    '''
    Feature: Model parallel, strategy:((2,2),(2,1)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_2_2_2_1 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_2_2_2_1")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_2_1_1_2():
    '''
    Feature: Model parallel, strategy:((2,1),(1,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_2_1_1_2 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_2_1_1_2")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_2_1_1_2_pp_lazy_init():
    '''
    Feature: Model parallel, strategy:((2,1),(1,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_2_1_1_2 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_pipeline_config")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_1_2_2_4():
    '''
    Feature: Model parallel, strategy:((1,2),(2,4)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_1_2_2_4 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_1_2_2_4")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_2_2_2_2():
    '''
    Feature: Model parallel, strategy:((2,2),(2,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_2_2_2_2 pytest -s -v "
                    "model_parallel.py::test_parallel_mp_compare_context_autoparallel_strategy_2_2_2_2")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_dp_lazy_init():
    '''
    Feature: Data parallel, strategy:((8,1),(1,1)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_lazy_init_logs/strategy_8_1_1_1 pytest -s -v "
                    "model_parallel_lazy_init.py::test_parallel_dp_compare_context_autoparallel_lazy_init")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_lazy_init():
    '''
    Feature: Model parallel, strategy:((1,1),(1,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_lazy_init_logs/strategy_1_1_1_2 pytest -s -v "
                    "model_parallel_lazy_init.py::test_parallel_mp_compare_context_autoparallel_lazy_init")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_2_1_1_2_pp_lazy_init():
    '''
    Feature: Model parallel, strategy:((2,1),(1,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_2_1_1_2 pytest -s -v "
                    "model_parallel_pipeline.py::test_parallel_mp_compare_context_autoparallel_pipeline_config_with_lazy_init")
    assert ret == 0


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_model_parallel_mp_2_1_1_2_pp_predict_lazy_init():
    '''
    Feature: Model parallel, strategy:((2,1),(1,2)).
    Description: Test model parallel.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./model_parallel_logs/strategy_2_1_1_2 pytest -s -v "
                    "model_parallel_pipeline_init.py::test_remove_redundancy_precision")
    assert ret == 0
