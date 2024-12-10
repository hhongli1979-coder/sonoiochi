#!/bin/bash
# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.ptes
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
set -e
BASE_PATH=$(cd "$(dirname $0)"; pwd)
COMPILE_CACHE_PATH=${BASE_PATH}/compile_cahe
TEST_MODE=$1
export MS_SIMULATION_LEVEL=1
export MS_ASCEND_CHECK_OVERFLOW_MODE=INFNAN_MODE
export MS_COMPILER_CACHE_ENABLE=1
export MS_COMPILER_CACHE_PATH=${COMPILE_CACHE_PATH}
export GLOG_v=3
export RANK_SIZE=32
export RANK_ID=0
export MS_DEV_RUNTIME_CONF="compile_statistics:True"
export MS_ENBALE_NUMA=1


run_test() {
    local run_number=$1
    LOG_FILE_PATH="${TEST_MODE}_run${run_number}.log"
    taskset -c 0-23 python ${BASE_PATH}/test_dryrun_llama_compile.py --test_mode ${TEST_MODE} > "${LOG_FILE_PATH}" 2>&1
}
run_test 1

if [ "$(ls -1 ${COMPILE_CACHE_PATH} | wc -l)" -gt 0 ]; then
    echo "llama2 in dryrun mode first compile end, begin to use compile cache for llama2 in second compile."
    rm -rf "${LOG_FILE_PATH}"
    run_test 2
    echo "Use compile cache for llama2 in second compile end, delete cache files."
    rm -rf "${COMPILE_CACHE_PATH}"
else
    echo "llama2 in dryrun mode first compile end, no compile cache exported."
fi

unset MS_SIMULATION_LEVEL
unset MS_ASCEND_CHECK_OVERFLOW_MODE
unset MS_COMPILER_CACHE_ENABLE
unset MS_COMPILER_CACHE_PATH
unset GLOG_v
unset RANK_SIZE
unset RANK_ID
unset MS_DEV_RUNTIME_CONF
unset MS_ENBALE_NUMA