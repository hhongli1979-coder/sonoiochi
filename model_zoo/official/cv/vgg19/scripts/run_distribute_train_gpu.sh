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

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run_distribute_train_gpu.sh DATA_PATH PRETRAINED_CKPT_PATH(OPTIONAL)"
echo "for example: bash run_distribute_train_gpu.sh /path/ImageNet2012/train pretrained_ckpt_path(optional)"
echo "=============================================================================================================="

if [ $# != 1 ] && [ $# != 2 ]
then
    echo "Usage: bash run_distribute_train_gpu.sh [DATASET_PATH] [PRETRAINED_CKPT_PATH](optional)"
    exit 1
fi

DATA_PATH=$1

if [ $# == 1 ]
then
    mpirun -n 8 --allow-run-as-root --output-filename log_output --merge-stderr-to-stdout \
      python train.py  \
        --device_target="GPU" \
        --is_distributed=1 \
        --data_path=$DATA_PATH  > output.train.log 2>&1 &
fi

if [ $# == 2 ]
then
    mpirun -n 8 --allow-run-as-root --output-filename log_output --merge-stderr-to-stdout \
      python train.py  \
        --device_target="GPU" \
        --is_distributed=1 \
        --data_path=$DATA_PATH  \
        --pre_trained=$2 > output.train.log 2>&1 &
fi
