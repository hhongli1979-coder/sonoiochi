#!/bin/bash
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

execute_path=$(pwd)
DEVICE_TARGET=$1
let FL_WORKER_NUM=$2
let FL_SERVER_NUM=$3
FL_SCHED_HOST=$4
let FL_SCHED_PORT=$5
let FL_SCHED_MANAGE_PORT=$6
let FL_SERVER_PORT=$7

echo "execute_path"
echo ${execute_path}

cd ${execute_path} && rm -rf ${execute_path}/scheduler/ && mkdir ${execute_path}/scheduler/ &&
cd ${execute_path}/scheduler/ && export GLOG_v=1 && python ./../../cross_device_lenet/cloud/test_lenet.py \
              --ms_role="MS_SCHED" \
              --device_target=$DEVICE_TARGET \
              --scheduler_ip=$FL_SCHED_HOST \
              --scheduler_port=$FL_SCHED_PORT \
              --scheduler_manage_port=$FL_SCHED_MANAGE_PORT \
              --server_num=$FL_SERVER_NUM \
              --worker_num=$FL_WORKER_NUM > scheduler.log 2>&1 &

cd ${execute_path} && rm -rf ${execute_path}/server/ && mkdir ${execute_path}/server/ &&
cd ${execute_path}/server/ && export GLOG_v=1 && python ./../../cross_device_lenet/cloud/test_lenet.py \
              --ms_role="MS_SERVER" \
              --device_target=$DEVICE_TARGET \
              --scheduler_ip=$FL_SCHED_HOST \
              --scheduler_port=$FL_SCHED_PORT \
              --server_num=$FL_SERVER_NUM \
              --node_id="fl-server-0" \
              --fl_server_port=$FL_SERVER_PORT \
              --worker_num=$FL_WORKER_NUM > server.log 2>&1 &

cd ${execute_path}
for((i=0; i<5; i++)); do
    echo "scheduler.log"
    cat ./scheduler/scheduler.log
    sleep 5
    echo "server.log"
    cat ./server/server.log
done

exit 1

cd ${execute_path}
ret=1
for((i=0; i<60; i++)); do
    status=`grep -s 'CLUSTER_READY' ./scheduler/scheduler.log`
    if [ "${status}" != "" ]; then
      echo "[INFO] cluster building network success."
      ret=0
      break
    else
      echo "[WARNING] cluster building network is not success yet."
    fi
    sleep 1
done

if [ "${ret}" != "0" ]; then
  exit 1
fi

ps -ef |grep -E $FL_SERVER_PORT | grep MS_SERVER | grep -v "grep" | awk '{print $2}'| xargs kill -9
sleep 3
cd ${execute_path}/server/ && export GLOG_v=1 && python ./../../cross_device_lenet/cloud/test_lenet.py \
              --ms_role="MS_SERVER" \
              --device_target=$DEVICE_TARGET \
              --scheduler_ip=$FL_SCHED_HOST \
              --scheduler_port=$FL_SCHED_PORT \
              --server_num=$FL_SERVER_NUM \
              --node_id="fl-server-0" \
              --fl_server_port=$FL_SERVER_PORT \
              --worker_num=$FL_WORKER_NUM > server_recovery.log 2>&1 &

cd ${execute_path}
ret=1
for((i=0; i<60; i++)); do
    status=`grep -s -c 'Prepare for building network success' ./scheduler/scheduler.log`
    if [ "${status}" == "2" ]; then
      echo "[INFO] test_lenet_server_recovery success."
      ret=0
      break
    else
      echo "[WARNING] test_lenet_server_recovery is not success yet."
    fi
    sleep 1
done
python ./../cross_device_lenet/cloud/finish_lenet.py --scheduler_port=$FL_SCHED_PORT

if [ "${ret}" == "0" ]; then
  exit 0
else
  exit 1
fi


