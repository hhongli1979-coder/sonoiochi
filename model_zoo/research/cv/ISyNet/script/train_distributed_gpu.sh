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
# below help function was adapted from 
# https://unix.stackexchange.com/questions/31414/how-can-i-pass-a-command-line-argument-into-a-shell-script
helpFunction()
{
   echo ""
   echo "Usage: $0 RANK_SIZE DATA_PATH"
   exit 1 # Exit script after printing help
}

# Print helpFunction in case parameters are empty
if [ $# -ne 2 ]
then
   echo "Some or all of the parameters are empty";
   helpFunction
fi

# Begin script in case all parameters are correct
cd ../ || exit
current_exec_path=$(pwd)
echo ${current_exec_path}

export SLOG_PRINT_TO_STDOUT=0
export RANK_SIZE=$1
export DATA_PATH=$2
export curtime
curtime=$(date '+%Y%m%d-%H%M%S')
echo $curtime
echo $curtime >> starttime
rm ${current_exec_path}/device_parallel/ -rf
mkdir ${current_exec_path}/device_parallel
cd ${current_exec_path}/device_parallel || exit
echo $curtime >> starttime

time mpirun -n $RANK_SIZE --allow-run-as-root python3 ${current_exec_path}/train.py \
                                --drop-connect 0 \
                                --num-classes 1000 \
                                --lr 0.1 \
                                --batch-size 128 \
                                --decay-epochs 30 \
                                --warmup-epochs 0 \
                                --decay-rate 0.1 \
                                --weight-decay 1e-5 \
                                --per_print_times 100 \
                                --epochs 100 \
                                --ckpt_save_epoch 1 \
                                --workers 8 \
                                --amp_level O0 \
                                --opt sgd \
                                --distributed \
                                --data_path "$DATA_PATH"  \
                                --GPU \
                                --ema 0 \
                                --jsonFile ../json/jsonArch_916.json \
                                --dataset_sink > isynet.log 2>&1 &

