#!/bin/bash
export RANK_SIZE=$1
export DATASET_PATH=$2
for ((i=0; i<RANK_SIZE;i++))
do
    export DEVICE_ID=`expr $i + 1`
    export RANK_ID=$i
    echo "start training for rank $i, device $DEVICE_ID"
    rm -rf ./log$i
    mkdir ./log$i
    cp *.py ./log$i
    cp -r siamfc ./log$i
    cd ./log$i || exit
    env > env.log
    echo "start training for rank $i, device $DEVICE_ID"
    python train.py --device_id=$i --data_path=$DATASET_PATH
    cd ..
done