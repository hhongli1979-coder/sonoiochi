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
def test_msrun_data_strategy_default_lazy_init():
    '''
    Feature: Model parallel, strategy:((1,1),(1,2)), dataset_strategy is data_parallel.
    Description: Test config dataset_strategy.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./dataset_strategy_lazy_init_logs/data_parallel pytest -s -v "
                    "set_dataset_strategy_lazy_init.py::test_dataset_strategy_default_lazy_init")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_data_strategy_fullbatch_lazy_init():
    '''
    Feature: Model parallel, strategy:((1,1),(1,2)), dataset_strategy is full_batch
    Description: Test config dataset_strategy.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./dataset_strategy_lazy_init_logs/full_batch pytest -s -v "
                    "set_dataset_strategy_lazy_init.py::test_dataset_strategy_fullbatch_lazy_init")
    assert ret == 0

@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="unessential")
def test_msrun_dataset_strategy_2_1_1_2_1_lazy_init():
    '''
    Feature: Model parallel, strategy:((1,1),(1,2)), dataset_strategy is ((2,1,1)(2,1))
    Description: Test config dataset_strategy.
    Expectation: Run success.
    '''
    ret = os.system("export GLOG_v=2 && msrun --worker_num=8 --local_worker_num=8 "
                    "--master_addr=127.0.0.1 --master_port=10807 "
                    "--join=True --log_dir=./dataset_strategy_lazy_init_logs/2_1_1_2_1 pytest -s -v "
                    "set_dataset_strategy_lazy_init.py::test_dataset_strategy_2_1_1_2_1_lazy_init")
    assert ret == 0
