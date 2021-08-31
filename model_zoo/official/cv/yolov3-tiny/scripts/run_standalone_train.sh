#!/bin/bash

if [ $# != 2 ]
then
    echo "Usage: sh run_standalone_train.sh [DATASET_PATH] [PRETRAINED_MODEL]"
exit 1
fi

get_real_path(){
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

DATASET_PATH=$(get_real_path $1)
echo $DATASET_PATH
PRETRAINED_MODEL=$(get_real_path $2)
echo $PRETRAINED_MODEL

if [ ! -d $DATASET_PATH ]
then
    echo "error: DATASET_PATH=$DATASET_PATH is not a directory"
exit 1
fi

if [ ! -f $PRETRAINED_MODEL ]
then
    echo "error: PRETRAINED_PATH=$PRETRAINED_MODEL is not a file"
exit 1
fi

export DEVICE_NUM=1
export DEVICE_ID=0
export RANK_ID=0
export RANK_SIZE=1

if [ -d "train" ];
then
    rm -rf ./train
fi
mkdir ./train
cp ../*.py ./train
cp ../*.yaml ./train
cp -r ../src ./train
cp -r ../model_utils ./train
cd ./train || exit
echo "start training for device $DEVICE_ID"
env > env.log

python train.py \
    --data_dir=$DATASET_PATH \
    --pretrained_model=$PRETRAINED_MODEL \
    --is_distributed=0 \
    --lr=0.001 \
    --loss_scale=1024 \
    --weight_decay=0.0005 \
    --ignore_threshold=0.5 \
    --max_epoch=320 \
    --warmup_epochs=4 \
    --lr_scheduler=cosine_annealing > log.txt 2>&1 &
cd ..