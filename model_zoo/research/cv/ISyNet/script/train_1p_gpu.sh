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

helpFunction()
{
   echo ""
   echo "Usage: $0 DEVICE_ID DATA_PATH"
   exit 1 # Exit script after printing help
}

# Print helpFunction in case parameters are empty
if [ $# -ne 2 ]
then
   echo "Some or all of the parameters are empty";
   helpFunction
fi

cd ../ || exit
current_exec_path=$(pwd)
echo ${current_exec_path}

export RANK_SIZE=1
export curtime
curtime=$(date '+%Y%m%d-%H%M%S')

export DEVICE_ID=$1
export DATA_PATH=$2

echo $curtime
rm ${current_exec_path}/device_$DEVICE_ID/ -rf
mkdir ${current_exec_path}/device_$DEVICE_ID
cd ${current_exec_path}/device_$DEVICE_ID || exit

time python3 ${current_exec_path}/train.py \
                                --drop-connect 0 \
                                --num-classes 1000 \
                                --lr 0.1 \
                                --batch-size 128 \
                                --decay-epochs 30 \
                                --warmup-epochs 0 \
                                --decay-rate 0.1 \
                                --weight-decay 1e-5 \
                                --epochs 120\
                                --ckpt_save_epoch 1 \
                                --workers 8 \
                                --amp_level O0 \
                                --opt sgd \
                                --data_path "$DATA_PATH" \
                                --GPU \
                                --deviceid "$DEVICE_ID" \
                                --ema 0 \
                                --jsonFile ../json/jsonArch_916.json


cd ${current_exec_path} || exit

