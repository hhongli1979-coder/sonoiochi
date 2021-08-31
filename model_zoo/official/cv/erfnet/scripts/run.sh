#! /bin/bash

ps -aux | grep "python -u ../train.py" | awk '{print $2}' | xargs kill -9

mkdir ./log_single_device
cd ./log_single_device

cityscapes_path="/path/to/cityscapes"
export RANK_SIZE=1
export DEVICE_ID=4

python -u ../train.py \
    --lr 5e-4 \
    --repeat 1 \
    --run_distribute false \
    --save_path './' \
    --mindrecord_train_data "../data/train.mindrecord" \
    > log.txt 2>&1

python -u ../eval.py \
  --data_path ${cityscapes_path} \
  --run_distribute false \
  --encode false \
  --model_root_path './' \
  --device_id ${DEVICE_ID} \
  > log_eval.txt 2>&1 &
