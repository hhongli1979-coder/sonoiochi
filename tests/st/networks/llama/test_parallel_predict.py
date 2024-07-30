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
"""
Test module for testing the paralleled llama interface used for mindformers.
How to run this:
pytest tests/st/test_model/test_llama_model/test_parallel_predict.py
"""
import os
from multiprocessing.pool import Pool

from tests.mark_utils import arg_mark

def run_command(command_info):
    cmd, log_path = command_info
    ret = os.system(cmd)
    return ret, log_path


def check_results(commands, results):
    error_idx = [_ for _ in range(len(results)) if results[_][0] != 0]
    for idx in error_idx:
        print(f"testcase {commands[idx]} failed. please check log {results[idx][1]}.")
        os.system(f"grep -E 'ERROR|error|Error' {results[idx][1]} -C 5")
    assert error_idx == []


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='allcards', essential_mark='essential')
def test_parallel_predict():
    """
    Feature: Trainer.predict()
    Description: Test trainer for predict.
    Expectation: AssertionError
    """
    os.environ['ASCEND_HOME_PATH'] = "/usr/local/Ascend/latest"
    os.environ["MS_ENABLE_LCCL"] = "1"
    os.environ["MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST"] = "MatMulAllReduce"
    os.environ["CUSTOM_MATMUL_SHUFFLE"] = "on"
    os.environ["RUN_MODE"] = "predict"
    sh_path = os.path.split(os.path.realpath(__file__))[0]
    os.system(f"source {sh_path}/env.sh")
    commands = [("export ASCEND_RT_VISIBLE_DEVICES=0,1 && export LCAL_IF_PORT=8228 "
                 f"&& bash {sh_path}/msrun_launch_llama.sh 2 test_predict 8118",
                 f"{sh_path}/test_predict/worker_0.log"),
                ("export ASCEND_RT_VISIBLE_DEVICES=2,3 && export LCAL_IF_PORT=8229 "
                 f"&& bash {sh_path}/msrun_launch_llama.sh 2 test_predict_bf16 8128",
                 f"{sh_path}/test_predict_bf16/worker_0.log"),
                ("export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 && unset MS_ENABLE_LCCL && "
                 "unset MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST && unset CUSTOM_MATMUL_SHUFFLE && "
                 f"bash {sh_path}/msrun_launch_llama.sh 4 test_train_pp 8138",
                 f"{sh_path}/test_train_pp/worker_0.log")
                ]

    with Pool(len(commands)) as pool:
        results = list(pool.imap(run_command, commands))
    check_results(commands, results)
