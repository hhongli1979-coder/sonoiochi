#! /bin/bash

ps -aux | grep "python -u ../../train.py" | awk '{print $2}' | xargs kill -9

export HCCL_CONNECT_TIMEOUT=600
export RANK_SIZE=8
export RANK_TABLE_FILE=../../rank_table_8pcs.json
cityscapes_path="/path/to/cityscapes"
devices=(0 1 2 3 4 5 6 7)

mkdir ./log
cd ./log

# train
for((i=0;i<RANK_SIZE;i++))
do
{
  mkdir ./log$i
  cd ./log$i
  export RANK_ID=$i
  export DEVICE_ID=${devices[i]}
  echo "start training for rank $i, device $DEVICE_ID"

  python -u ../../train.py \
    --lr 1.2e-3 \
    --repeat 4 \
    --run_distribute true \
    --save_path './' \
    --mindrecord_train_data "../../data/train.mindrecord" \
    > log.txt 2>&1
  cd ../
} &
done
wait

# eval
cd ./log0
for((i=0;i<RANK_SIZE;i++))
do
{
  export RANK_ID=$i
  export DEVICE_ID=${devices[i]}
  echo "start eval for rank $i, device $DEVICE_ID"
  python -u ../../eval.py \
    --data_path ${cityscapes_path} \
    --run_distribute true \
    --encode false \
    --model_root_path './' \
    --device_id ${devices[i]} \
    > log${i}_eval.txt 2>&1 &
}
done
