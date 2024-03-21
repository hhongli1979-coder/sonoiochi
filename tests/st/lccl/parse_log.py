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
import re
import sys
import subprocess

grep_avg_time_cmd = "grep -rn 'Time cost AllReduce' "
lccl_log_dir = "lccl_log/"
hccl_log_dir = "hccl_log/"
all_time_cost = {}
run_count = 1000

def CalcAvgTime(log_dir):
    for i in range(8):
        worker_log = f"worker_{i}.log"
        cmd = grep_avg_time_cmd + log_dir + worker_log
        print("grep command is", cmd, flush=True)
        output = subprocess.getoutput(cmd + "|awk '{print $NF}'")
        l = output.splitlines()
        for i in range(len(l) // run_count):
            time_cost = l[i * run_count: (i + 1) * run_count]
            int_time_cost = [int(x) for x in time_cost]
            # print(f"time cost for {i} is {time_cost} {len(time_cost)}")
            print(f"avg time cost in {worker_log} for {i} is {sum(int_time_cost) / len(int_time_cost)}")
            if str(i) not in all_time_cost:
                all_time_cost[str(i)] = [sum(int_time_cost) / len(int_time_cost)]
            else:
                all_time_cost[str(i)].append(sum(int_time_cost) / len(int_time_cost))
    print(all_time_cost)
    for key, value in all_time_cost.items():
        print(f"{log_dir} avg time cost across workers for {key} data is {sum(value) / len(value)}")

CalcAvgTime(lccl_log_dir)
CalcAvgTime(hccl_log_dir)

