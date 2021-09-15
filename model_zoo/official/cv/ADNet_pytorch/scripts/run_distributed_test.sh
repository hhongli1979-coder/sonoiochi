#!/bin/bash
# applicable to Ascend

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run.sh DATA_PATH RANK_TABLE_FILE RANK_SIZE RANK_START"
echo "For example: bash run_distributed_test.sh  /path/rank_table.json 16 0 weight_file"
echo "It is better to use the absolute path."
echo "=============================================================================================================="
execute_path=$(pwd)
echo ${execute_path}
script_self=$(readlink -f "$0")
self_path=$(dirname "${script_self}")
echo ${self_path}

export RANK_TABLE_FILE=$1
export RANK_SIZE=$2
RANK_START=$3

DEVICE_START=0
for((i=0;i<$RANK_SIZE;i++));
do
  export RANK_ID=$i
  export DEVICE_ID=$((RANK_START + i))
  echo "Start test for rank $RANK_ID, device $DEVICE_ID."
  python3.7 -u mains/ADNet_test.py --distributed --weight_file $4> log$i 2>&1 &
done