#!/bin/bash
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
set -e
BASE_PATH=$(cd "$(dirname $0)"; pwd)
USE_DEVICE_NUM=$1
TEST_MODE=$2
PORT=$3

export MS_MEMORY_POOL_RECYCLE=1
if [[ ${TEST_MODE} == *"predict"* ]]; then
    export MS_ENABLE_LCCL=1
    export MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST="MatMulAllReduce"
    export CUSTOM_MATMUL_SHUFFLE="on"
    export RUN_MODE="predict"
else
    unset MS_ENABLE_LCCL
    unset MS_INTERNAL_ENABLE_CUSTOM_KERNEL_LIST
    unset CUSTOM_MATMUL_SHUFFLE
    unset RUN_MODE
fi


msrun --worker_num=${USE_DEVICE_NUM} --local_worker_num=${USE_DEVICE_NUM}  --master_port=${PORT} --log_dir=${TEST_MODE} --join=True \
${BASE_PATH}/parallel_llama.py --${TEST_MODE} True >${TEST_MODE}.log 2>&1
