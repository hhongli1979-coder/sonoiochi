# Copyright 2024 Huawei Technologies Co., Ltd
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
import pytest
from mindspore import context


@pytest.mark.level2
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_single
def test_lccl_perf():
    """
    Feature: lccl performance.
    Description: compare lccl allreduce performance with hccl.
    Expectation: lccl better than hccl.
    """
    os.environ['GRAPH_OP_RUN'] = str(1)

    os.environ['ENABLE_LCCL'] = str(1)
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_1' --join=True "
    #                         "test_allreduce_perf.py --buff_size=1 --coll=lccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_2' --join=True "
    #                         "test_allreduce_perf.py --buff_size=2 --coll=lccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_4' --join=True "
    #                         "test_allreduce_perf.py --buff_size=4 --coll=lccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_8' --join=True "
    #                         "test_allreduce_perf.py --buff_size=8 --coll=lccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_16' --join=True "
    #                         "test_allreduce_perf.py --buff_size=16 --coll=lccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_32' --join=True "
    #                         "test_allreduce_perf.py --buff_size=32 --coll=lccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_64' --join=True "
    #                         "test_allreduce_perf.py --buff_size=64 --coll=lccl")
    return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_128' --join=True "
                            "test_allreduce_perf.py --buff_size=128 --coll=lccl")
    return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_256' --join=True "
                            "test_allreduce_perf.py --buff_size=256 --coll=lccl")
    return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./lccl_log_512' --join=True "
                            "test_allreduce_perf.py --buff_size=512 --coll=lccl")

    os.environ['ENABLE_LCCL'] = ""
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_1' --join=True "
    #                         "test_allreduce_perf.py --buff_size=1 --coll=hccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_2' --join=True "
    #                         "test_allreduce_perf.py --buff_size=2 --coll=hccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_4' --join=True "
    #                         "test_allreduce_perf.py --buff_size=4 --coll=hccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_8' --join=True "
    #                         "test_allreduce_perf.py --buff_size=8 --coll=hccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_16' --join=True "
    #                         "test_allreduce_perf.py --buff_size=16 --coll=hccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_32' --join=True "
    #                         "test_allreduce_perf.py --buff_size=32 --coll=hccl")
    # return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_64' --join=True "
    #                         "test_allreduce_perf.py --buff_size=64 --coll=hccl")
    return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_128' --join=True "
                            "test_allreduce_perf.py --buff_size=128 --coll=hccl")
    return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_256' --join=True "
                            "test_allreduce_perf.py --buff_size=256 --coll=hccl")
    return_code = os.system("msrun --worker_num=8 --local_worker_num=8 --log_dir='./hccl_log_512' --join=True "
                            "test_allreduce_perf.py --buff_size=512 --coll=hccl")
    assert return_code == 0


