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
if [ $# -ne 4 ] && [ $# -ne 5 ]
then
    echo "=============================================================================================================="
    echo "Please run the script as: "
    echo "bash run_standalone_finetune.sh [TASK_TYPE] [PRETRAIN_MODEL] [DATA_PATH] [DEVICE_ID] [EVAL_CKPT_PATH](optional)"
    echo "for example: sh scripts/run_standalone_finetune_gpu.sh msra_ner /path/ckpt_dir/ /path/msra_ner/ 0"
    echo "TASK_TYPE including [msra_ner, chnsenticorp]"
    echo "if EVAL_CKPT_PATH is not none, just do eval"
    echo "=============================================================================================================="
exit 1
fi


expr $4 + 8 &>/dev/null
if [ $? != 0 ]; then
  echo "DEVICE_ID=$4 is not an integer!"
  exit 1
else
  DEVICE_ID=$4
fi

export CUDA_VISIBLE_DEVICES=$DEVICE_ID

get_real_path() {
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

CUR_DIR=`pwd`
MODEL_PATH=$(get_real_path $2)
DATA_PATH=$(get_real_path $3)

TASK_TYPE=$1
case $TASK_TYPE in
  "msra_ner")
    PY_NAME=run_ernie_ner
    NUM_LABELS=7
    NUM_EPOCH=6
    TRAIN_BATCH_SIZE=16
    EVAL_BATCH_SIZE=16
    LABEL_MAP="${DATA_PATH}/label_map.json"
    ;;
  "chnsenticorp")
    PY_NAME=run_ernie_classifier
    NUM_LABELS=3
    NUM_EPOCH=10
    TRAIN_BATCH_SIZE=24
    EVAL_BATCH_SIZE=32
    LABEL_MAP=""
    ;;
  *)
    echo "=============================================================================================================="
    echo "ERROR, TASK_TYPE=$TASK_TYPE not in [msra_ner, chnsenticorp]!"
    echo "=============================================================================================================="
    exit 1
  esac

EXECUTE_PATH=$(realpath $(dirname $(dirname $0)))
TRAIN_OUTPUT=${EXECUTE_PATH}/train_standalone_$TASK_TYPE
if [ -d $TRAIN_OUTPUT ] && [ $# = 4 ];
then
    rm -rf $TRAIN_OUTPUT
fi
mkdir -p $TRAIN_OUTPUT
cd $TRAIN_OUTPUT
cp -rf ../src ./
cp -f ../${PY_NAME}.py ./

SAVE_PATH=./save_models
mkdir -p ms_log
mkdir -p save_models
export GLOG_log_dir=${TRAIN_OUTPUT}/ms_log
export GLOG_logtostderr=0

if [ $# = 4 ]; then
  echo "=============================================================================================================="
  echo "start training ${TASK_TYPE} on device_id=$DEVICE_ID ..."
  echo "you can see log at ${GLOG_log_dir}/${TASK_TYPE}_train_log.txt"
  echo "=============================================================================================================="
  eval_data_type="dev"
  log_type="train"
  load_finetune_checkpoint_path=""
  do_train="true"
else
  echo "=============================================================================================================="
  echo "start eval ${TASK_TYPE} on device_id=$DEVICE_ID ..."
  echo "you can see log at ${GLOG_log_dir}/${TASK_TYPE}_eval_log.txt"
  echo "=============================================================================================================="
  eval_data_type="test"
  log_type="eval"
  load_finetune_checkpoint_path=$(get_real_path $5)
  do_train="false"
fi

python ${TRAIN_OUTPUT}/${PY_NAME}.py \
    --task_type=$TASK_TYPE \
    --device_target="GPU" \
    --number_labels=${NUM_LABELS} \
    --label_map_config=${LABEL_MAP} \
    --do_train=$do_train \
    --do_eval="true" \
    --epoch_num=${NUM_EPOCH} \
    --train_data_shuffle="true" \
    --eval_data_shuffle="false" \
    --train_batch_size=$TRAIN_BATCH_SIZE \
    --eval_batch_size=$EVAL_BATCH_SIZE \
    --save_finetune_checkpoint_path="${SAVE_PATH}" \
    --load_pretrain_checkpoint_path="${MODEL_PATH}/ernie.ckpt" \
    --load_finetune_checkpoint_path=${load_finetune_checkpoint_path} \
    --train_data_file_path="${DATA_PATH}/${TASK_TYPE}_train.mindrecord" \
    --eval_data_file_path="${DATA_PATH}/${TASK_TYPE}_${eval_data_type}.mindrecord" > ${GLOG_log_dir}/${TASK_TYPE}_${log_type}_log.txt 2>&1 &