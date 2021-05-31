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

if [ $# != 4 ] && [ $# != 3 ] && [ $# != 6 ] && [ $# != 5 ]; then
  echo "Usage: sh run_distribute_train.sh [DATASET_NAME] [DATASET_PATH] [PLATFORM] [RANK_TABLE_FILE](if Ascend) [EVAL_DATASET_NAME](optional) [EVAL_DATASET_PATH](optional)"
  exit 1
fi

get_real_path() {
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

DATASET_NAME=$1
PLATFORM=$3

export DEVICE_NUM=2
export RANK_SIZE=8

PATH2=$(get_real_path $2)
if [ ! -d $PATH2 ]; then
  echo "error: DATASET_PATH=$PATH2 is not a directory"
  exit 1
fi


if [ "GPU" == $PLATFORM ]; then
  rm -rf ./train_parallel
  mkdir ./train_parallel
  cp ../*.py ./train_parallel
  cp *.sh ./train_parallel
  cp -r ../src ./train_parallel
  cd ./train_parallel || exit
  echo "start distributed training with $DEVICE_NUM GPUs."
  env >env.log
  if [ $# == 3 ]; then
    mpirun --allow-run-as-root -n $DEVICE_NUM python train.py --run_distribute --platform GPU --dataset $DATASET_NAME --dataset_path $PATH2 > log.txt 2>&1 &
  elif [ $# == 5 ]; then
    EVAL_DATASET_NAME=$4
    EVAL_DATASET_PATH=$5
    mpirun --allow-run-as-root -n $DEVICE_NUM python train.py --run_distribute --platform GPU --dataset $DATASET_NAME --dataset_path $PATH2 --eval_dataset $EVAL_DATASET_NAME --eval_dataset_path $EVAL_DATASET_PATH --run_eval True --save_best_ckpt True --eval_start_epoch 5 --eval_interval 1 > log.txt 2>&1 &
  else
    echo "Usage: sh run_distribute_train.sh [DATASET_NAME] [DATASET_PATH] [PLATFORM] [RANK_TABLE_FILE](if Ascend) [EVAL_DATASET_NAME](optional) [EVAL_DATASET_PATH](optional)"
  fi
  cd ..
elif [ "Ascend" == $PLATFORM ]; then
  PATH1=$(get_real_path $4)
  if [ ! -f $PATH1 ]; then
    echo "error: RANK_TABLE_FILE=$PATH1 is not a file"
    exit 1
  fi
  
  ulimit -u unlimited
  export RANK_TABLE_FILE=$PATH1
  
  for ((i = 0; i < ${DEVICE_NUM}; i++)); do
    export DEVICE_ID=$i
    export RANK_ID=$i
    rm -rf ./train_parallel$i
    mkdir ./train_parallel$i
    cp ../*.py ./train_parallel$i
    cp *.sh ./train_parallel$i
    cp -r ../src ./train_parallel$i
    cd ./train_parallel$i || exit
    echo "start training for rank $RANK_ID, device $DEVICE_ID"
    env >env.log
    python train.py --platform=Ascend --dataset_path=$PATH2 --run_distribute --dataset=$DATASET_NAME > log.txt 2>&1 &
    cd ..
  done
else
  echo "error: PLATFORM=$PLATFORM is not support, only support Ascend and GPU."
fi

