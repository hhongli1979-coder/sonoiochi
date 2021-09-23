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
  
export DATA_PATH=$1
export DEVICE_ID=$2
export TRAIN_CLASS=$3
export EPOCHS=$4
export DEVICE_NUM=$5

rm -rf distribute_output
mkdir distribute_output
mpirun --allow-run-as-root -n $DEVICE_NUM --output-filename log_output --merge-stderr-to-stdout \
  python ../train.py --dataset_root=$DATA_PATH \
                --device_id=$DEVICE_ID --device_target="GPU" \
                --classes_per_it_tr=$TRAIN_CLASS \
                --experiment_root="./distribute_output" \
                --epochs=$EPOCHS > distribute_log 2>&1 &
