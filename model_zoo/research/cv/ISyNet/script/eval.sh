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
cd ../ || exit
current_exec_path=$(pwd)
echo ${current_exec_path}

export RANK_SIZE=1
export start=0:7
export curtime
curtime=$(date '+%Y%m%d-%H%M%S')
echo "$curtime"

rm ${current_exec_path}/device${start}_$curtime/ -rf
mkdir ${current_exec_path}/device${start}_$curtime
cd ${current_exec_path}/device${start}_$curtime || exit

export DEVICE_ID=$1
export DATA_PATH=$2
time python3 ${current_exec_path}/eval.py \
                                --num-classes 1000 \
                                --batch-size 128 \
                                --workers 8 \
                                --data_path "$DATA_PATH" \
                                --GPU \
                                --ckpt ${current_exec_path}/ckpt/837.ckpt \
                                --weight_standardization 1 \
                                --lastBN 1 \
                                --deviceid $DEVICE_ID \
                                --jsonFile ${current_exec_path}/json/jsonArch_837.json

