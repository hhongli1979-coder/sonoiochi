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
if [ $# -ne 4 ] && [  $# -ne 5 ]
then
    echo "=============================================================================================================="
    echo "Please run the script as: "
    echo "bash run_standalone_eval_gpu.sh [TASK_TYPE] [DEVICE_ID] [EVAL_CKPT_PATH] [DATA_DIR] [PRETRAIN_MODEL_DIR](optional, default is '')"
    echo "for example: bash scripts/run_standalone_eval_gpu.sh xnli 0 /path/save_models/xnli-7-3_767.ckpt /path/xnli/"
    echo "TASK_TYPE including [msra_ner, chnsenticorp, xnli, dbqa, drcd]"
    echo "[msra_ner] need LABEL_MAP"
    echo "[dbqa, drcd] need EVAL_JSON_PATH and {PRETRAIN_MODEL_DIR}/vocab.txt"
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
DATA_TYPE="test"
TASK_TYPE=$1
expr $2 + 8 &>/dev/null
if [ $? != 0 ]; then
  echo "DEVICE_ID=$2 is not an integer!"
  exit 1
else
  DEVICE_ID=$2
fi
export CUDA_VISIBLE_DEVICES=$DEVICE_ID
MODEL_PATH=$(get_real_path $3)
DATA_DIR=$(get_real_path $4)
if [ $# -eq 5 ]
then
  vocab_path=$(get_real_path $5)/vocab.txt
else
  vocab_path=""
fi

case $TASK_TYPE in
  "msra_ner")
    PY_NAME=run_ernie_ner
    NUM_LABELS=7
    EVAL_BATCH_SIZE=32
    LABEL_MAP="${DATA_DIR}/label_map.json"
    EVAL_DATA_PATH="${DATA_DIR}/msra_ner_${DATA_TYPE}.mindrecord"
    EVAL_JSON_PATH=""
    ;;
  "chnsenticorp")
    PY_NAME=run_ernie_classifier
    NUM_LABELS=3
    EVAL_BATCH_SIZE=32
    LABEL_MAP=""
    EVAL_DATA_PATH="${DATA_DIR}/chnsenticorp_${DATA_TYPE}.mindrecord"
    EVAL_JSON_PATH=""
    ;;
  "xnli")
    PY_NAME=run_ernie_classifier
    NUM_LABELS=3
    EVAL_BATCH_SIZE=32
    LABEL_MAP=""
    EVAL_DATA_PATH="${DATA_DIR}/xnli_${DATA_TYPE}.mindrecord"
    EVAL_JSON_PATH=""
    ;;
  "dbqa")
    PY_NAME=run_ernie_classifier
    NUM_LABELS=2
    EVAL_BATCH_SIZE=32
    LABEL_MAP=""
    EVAL_DATA_PATH="${DATA_DIR}/dbqa_${DATA_TYPE}.mindrecord"
    EVAL_JSON_PATH=""
    ;;
  "drcd")
    PY_NAME=run_ernie_mrc
    NUM_LABELS=2
    EVAL_BATCH_SIZE=32
    LABEL_MAP=""
    EVAL_DATA_PATH="${DATA_DIR}/drcd_${DATA_TYPE}.mindrecord"
    EVAL_JSON_PATH="${DATA_DIR}/${DATA_TYPE}.json"
    ;;
  *)
    echo "=============================================================================================================="
    echo "ERROR, TASK_TYPE=$TASK_TYPE not in [msra_ner, chnsenticorp, xnli, dbqa, drcd]!"
    echo "=============================================================================================================="
    exit 1
  esac

EXECUTE_PATH=$(realpath $(dirname $(dirname $0)))
EVAL_OUTPUT=${EXECUTE_PATH}/eval_$TASK_TYPE
if [ -d $EVAL_OUTPUT ]
then
    rm -rf $EVAL_OUTPUT
fi
mkdir -p $EVAL_OUTPUT
cd $EVAL_OUTPUT
cp -r ../src ./
cp -f ../${PY_NAME}.py ./
mkdir -p ms_log
export GLOG_log_dir=${EVAL_OUTPUT}/ms_log
export GLOG_logtostderr=0
env > ./ms_log/env.log
echo "=============================================================================================================="
echo "start eval ${TASK_TYPE} on device_id=$DEVICE_ID ..."
echo "you can see log at ${GLOG_log_dir}/${TASK_TYPE}_eval_log.txt"
echo "=============================================================================================================="
python ${EVAL_OUTPUT}/${PY_NAME}.py \
    --task_type=$TASK_TYPE \
    --device_target="GPU" \
    --number_labels=${NUM_LABELS} \
    --label_map_config=${LABEL_MAP} \
    --vocab_path=${vocab_path} \
    --do_train="false" \
    --do_eval="true" \
    --eval_data_shuffle="false" \
    --eval_batch_size=$EVAL_BATCH_SIZE \
    --load_finetune_checkpoint_path=${MODEL_PATH} \
    --eval_data_file_path=${EVAL_DATA_PATH} \
    --eval_json_path=${EVAL_JSON_PATH} > ${GLOG_log_dir}/${TASK_TYPE}_eval_log.txt 2>&1 &
