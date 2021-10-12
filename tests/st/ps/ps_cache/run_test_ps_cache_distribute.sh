#!/bin/bash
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

script_self=$(readlink -f "$0")
self_path=$(dirname "${script_self}")
export MS_COMM_TYPE=zmq
export MS_SCHED_NUM=1
DEVICE_TARGET=$1
export RANK_SIZE=$2
export MS_WORKER_NUM=$RANK_SIZE
export MS_SERVER_NUM=1
export MS_SCHED_HOST=$3
export MS_SCHED_PORT=$4
export SPARSE=$5

if [[ ! -n "$5" ]]; then
  export SPARSE=0
fi

export MS_ROLE=MS_SCHED
rm -rf ${self_path}/sched/
mkdir ${self_path}/sched/
cd ${self_path}/sched/ || exit
python ${self_path}/test_ps_cache_distribute.py --device_target=$DEVICE_TARGET >sched.log 2>&1 &

export MS_ROLE=MS_PSERVER
rm -rf ${self_path}/server/
mkdir ${self_path}/server/
cd ${self_path}/server/ || exit
python ${self_path}/test_ps_cache_distribute.py --device_target=$DEVICE_TARGET >server.log 2>&1 &

export MS_ROLE=MS_WORKER
if [[ "X$DEVICE_TARGET" == "XAscend" ]]; then
  for((i=0;i<$MS_WORKER_NUM;i++));
  do
    rm -rf ${self_path}/worker_$i/
    mkdir ${self_path}/worker_$i/
    cd ${self_path}/worker_$i/ || exit
    export RANK_ID=$i
    export DEVICE_ID=$i
    python ${self_path}/test_ps_cache_distribute.py --device_target=$DEVICE_TARGET --sparse=$SPARSE &>worker_$i.log 2>&1 &
  done
else
  rm -rf ${self_path}/worker/
  mkdir ${self_path}/worker/
  cd ${self_path}/worker/ || exit
  mpirun --allow-run-as-root -n $RANK_SIZE --output-filename log_output --merge-stderr-to-stdout   \
    python ${self_path}/test_ps_cache_distribute.py --device_target=$DEVICE_TARGET --sparse=$SPARSE >worker.log 2>&1 &
fi

wait $!
exit $?

