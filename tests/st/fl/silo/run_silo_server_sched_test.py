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
# ============================================================================

import argparse
import subprocess

parser = argparse.ArgumentParser(description="Run test_silo_lenet.py case")
parser.add_argument("--device_target", type=str, default="GPU")
parser.add_argument("--server_mode", type=str, default="FEDERATED_LEARNING")
parser.add_argument("--worker_num", type=int, default=1)
parser.add_argument("--server_num", type=int, default=1)
parser.add_argument("--scheduler_ip", type=str, default="127.0.0.1")
parser.add_argument("--scheduler_port", type=int, default=8113)
parser.add_argument("--fl_server_port", type=int, default=6666)
parser.add_argument("--enable_fl_client", type=bool, default=False)

args, _ = parser.parse_known_args()
device_target = args.device_target
server_mode = args.server_mode
worker_num = args.worker_num
server_num = args.server_num
scheduler_ip = args.scheduler_ip
scheduler_port = args.scheduler_port
fl_server_port = args.fl_server_port
start_fl_job_cnt = args.start_fl_job_cnt
enable_fl_client = args.enable_fl_client

cmd_sched = "execute_path=$(pwd) && self_path=$(dirname \"${script_self}\") && rm -rf ${execute_path}/scheduler/ &&"
cmd_sched += "mkdir ${execute_path}/scheduler/ &&"
cmd_sched += "cd ${execute_path}/scheduler/ || exit &&"
cmd_sched += "python ${self_path}/../test_silo_lenet.py"
cmd_sched += " --device_target=" + device_target
cmd_sched += " --server_mode=" + server_mode
cmd_sched += " --ms_role=MS_SCHED"
cmd_sched += " --worker_num=" + str(worker_num)
cmd_sched += " --server_num=" + str(server_num)
cmd_sched += " --scheduler_ip=127.0.0.1"
cmd_sched += " --scheduler_port=" + str(scheduler_port)
cmd_sched += " --fl_server_port=" + str(fl_server_port)
cmd_sched += " --start_fl_job_cnt=" + str(start_fl_job_cnt)
cmd_sched += " > scheduler.log 2>&1 &"


cmd_server = "execute_path=$(pwd) && self_path=$(dirname \"${script_self}\") && \
                for((i=0;i<" + str(server_num) + ";i++)); "
cmd_server += "do "
cmd_server += "rm -rf ${execute_path}/server_$i/ &&"
cmd_server += "mkdir ${execute_path}/server_$i/ &&"
cmd_server += "cd ${execute_path}/server_$i/ || exit &&"
cmd_server += "python ${self_path}/../test_silo_lenet.py"
cmd_server += " --device_target=" + device_target
cmd_server += " --server_mode=" + server_mode
cmd_server += " --ms_role=MS_SERVER"
cmd_server += " --worker_num=" + str(worker_num)
cmd_server += " --server_num=" + str(server_num)
cmd_server += " --scheduler_ip=127.0.0.1"
cmd_server += " --scheduler_port=" + str(scheduler_port)
cmd_server += " --fl_server_port=" + str(fl_server_port)
cmd_sched += " --start_fl_job_cnt=" + str(start_fl_job_cnt)
cmd_server += " > server.log 2>&1 &"
cmd_server += " done"

subprocess.call(['bash', '-c', cmd_sched])
subprocess.call(['bash', '-c', cmd_server])
