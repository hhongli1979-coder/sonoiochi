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
if [ $# -ne 3 ] && [ $# -ne 4 ]
then
    echo "=============================================================================================================="
    echo "Please run the script as: "
    echo "sh run_distribute_finetune.sh [TASK_TYPE] [PRETRAIN_MODEL] [DATA_PATH] [EVAL_CKPT_PATH](optional)"
    echo "for example: bash scripts/run_distribute_finetune_gpu.sh xnli /path/ckpt_dir/ /path/xnli/"
    echo "TASK_TYPE including [xnli, dbqa, drcd, cmrc]"
    echo "if EVAL_CKPT_PATH is not none, just do eval"
    echo "=============================================================================================================="
exit 1
fi

get_real_path(){
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

ulimit -u unlimited
mkdir -p ms_log
mkdir -p save_models
CUR_DIR=`pwd`
MODEL_PATH=$(get_real_path $2)
DATA_PATH=$(get_real_path $3)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

TASK_TYPE=$1
case $TASK_TYPE in
  "xnli")
    PY_NAME=run_ernie_classifier
    NUM_LABELS=3
    NUM_EPOCH=3
    TRAIN_BATCH_SIZE=64
    EVAL_BATCH_SIZE=64
    TRAIN_DATA_PATH="${DATA_PATH}/xnli_train.mindrecord0"
    DEV_DATA_PATH="${DATA_PATH}/xnli_dev.mindrecord"
    DEV_JSON_PATH=""
    TEST_DATA_PATH="${DATA_PATH}/xnli_test.mindrecord"
    TEST_JSON_PATH=""
    ;;
  "dbqa")
    PY_NAME=run_ernie_classifier
    NUM_LABELS=2
    NUM_EPOCH=3
    TRAIN_BATCH_SIZE=64
    EVAL_BATCH_SIZE=64
    TRAIN_DATA_PATH="${DATA_PATH}/dbqa_train.mindrecord0"
    DEV_DATA_PATH="${DATA_PATH}/dbqa_dev.mindrecord"
    DEV_JSON_PATH="${DATA_PATH}/dev.json"
    TEST_DATA_PATH="${DATA_PATH}/dbqa_test.mindrecord"
    TEST_JSON_PATH="${DATA_PATH}/test.json"
    ;;
  "drcd")
    PY_NAME=run_ernie_mrc
    NUM_LABELS=2
    NUM_EPOCH=3
    TRAIN_BATCH_SIZE=16
    EVAL_BATCH_SIZE=16
    TRAIN_DATA_PATH="${DATA_PATH}/drcd_train.mindrecord0"
    DEV_DATA_PATH="${DATA_PATH}/drcd_dev.mindrecord"
    DEV_JSON_PATH="${DATA_PATH}/dev.json"
    TEST_DATA_PATH="${DATA_PATH}/drcd_test.mindrecord"
    TEST_JSON_PATH="${DATA_PATH}/test.json"
    ;;
  "cmrc")
    PY_NAME=run_ernie_mrc
    NUM_LABELS=2
    NUM_EPOCH=3
    TRAIN_BATCH_SIZE=16
    EVAL_BATCH_SIZE=16
    TRAIN_DATA_PATH="${DATA_PATH}/cmrc_train.mindrecord"
    DEV_DATA_PATH="${DATA_PATH}/cmrc_dev.mindrecord"
    DEV_JSON_PATH="${DATA_PATH}/dev.json"
    TEST_DATA_PATH="${DATA_PATH}/cmrc_test.mindrecord"
    TEST_JSON_PATH="${DATA_PATH}/test.json"
    ;;
  *)
    echo "=============================================================================================================="
    echo "ERROR, TASK_TYPE=$TASK_TYPE not in ['xnli', 'dbqa', 'drcd', 'cmrc']!"
    echo "=============================================================================================================="
    exit 1
  esac

EXECUTE_PATH=$(realpath $(dirname $(dirname $0)))
TRAIN_OUTPUT=${EXECUTE_PATH}/train_distributed_$TASK_TYPE
if [ -d $TRAIN_OUTPUT ]  && [ $# = 3 ];
then
    rm -rf $TRAIN_OUTPUT
fi
mkdir -p $TRAIN_OUTPUT
cd $TRAIN_OUTPUT
cp -rf ../src ./
cp -f ../${PY_NAME}.py ./
SAVE_PATH=./save_models
mkdir -p save_models
mkdir -p ms_log
export GLOG_log_dir=${TRAIN_OUTPUT}/ms_log
export GLOG_logtostderr=0

if [ $# = 3 ]
then
  RANK_SIZE=8
  echo "=============================================================================================================="
  echo "start eval ${TASK_TYPE} on device_id=$CUDA_VISIBLE_DEVICES ..."
  echo "you can see log at ${GLOG_log_dir}/${TASK_TYPE}_train_log.txt"
  echo "=============================================================================================================="
  mpirun --allow-run-as-root -n $RANK_SIZE --output-filename ms_log --merge-stderr-to-stdout \
      python ${CUR_DIR}/$PY_NAME.py \
          --task_type=$TASK_TYPE \
          --device_target="GPU" \
          --run_distribute="true" \
          --vocab_path="${MODEL_PATH}/vocab.txt" \
          --do_train="true" \
          --do_eval="true" \
          --epoch_num=$NUM_EPOCH \
          --number_labels=$NUM_LABELS \
          --train_data_shuffle="true" \
          --eval_data_shuffle="false" \
          --train_batch_size=$TRAIN_BATCH_SIZE \
          --eval_batch_size=$EVAL_BATCH_SIZE \
          --save_finetune_checkpoint_path="${SAVE_PATH}" \
          --load_pretrain_checkpoint_path="${MODEL_PATH}/ernie.ckpt" \
          --train_data_file_path=$TRAIN_DATA_PATH \
          --eval_data_file_path=$DEV_DATA_PATH \
          --eval_json_path=$DEV_JSON_PATH &> ${GLOG_log_dir}/${TASK_TYPE}_train_log.txt &
else
  export CUDA_VISIBLE_DEVICES=0
  load_finetune_checkpoint_path=$(get_real_path $4)
  echo "=============================================================================================================="
  echo "start eval ${TASK_TYPE} on device_id=$CUDA_VISIBLE_DEVICES ..."
  echo "you can see log at ${GLOG_log_dir}/${TASK_TYPE}_eval_log.txt"
  echo "=============================================================================================================="
  python ${CUR_DIR}/$PY_NAME.py \
          --task_type=$TASK_TYPE \
          --device_target="GPU" \
          --run_distribute="true" \
          --vocab_path="${MODEL_PATH}/vocab.txt" \
          --do_train="true" \
          --do_eval="false" \
          --epoch_num=$NUM_EPOCH \
          --number_labels=$NUM_LABELS \
          --train_data_shuffle="true" \
          --eval_data_shuffle="false" \
          --train_batch_size=$TRAIN_BATCH_SIZE \
          --eval_batch_size=$EVAL_BATCH_SIZE \
          --save_finetune_checkpoint_path="${SAVE_PATH}" \
          --load_pretrain_checkpoint_path="${MODEL_PATH}/ernie.ckpt" \
          --load_finetune_checkpoint_path=${load_finetune_checkpoint_path} \
          --train_data_file_path=$TRAIN_DATA_PATH \
          --eval_data_file_path=$TEST_DATA_PATH \
          --eval_json_path=$TEST_JSON_PATH &> ${GLOG_log_dir}/${TASK_TYPE}_eval_log.txt &
fi
