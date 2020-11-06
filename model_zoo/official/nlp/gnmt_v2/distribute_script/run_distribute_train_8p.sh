#!/bin/bash
current_exec_path=$(pwd)
echo ${current_exec_path}

export RANK_TABLE_FILE=/home/workspace/gnmt_v2/distribute_script/rank_table_8p.json
export MINDSPORE_HCCL_CONFIG_PATH=/home/workspace/gnmt_v2/distribute_script/rank_table_8p.json

echo $RANK_TABLE_FILE
export RANK_SIZE=8

for((i=0;i<=7;i++));
do
    rm -rf ${current_exec_path}/device$i
    mkdir ${current_exec_path}/device$i
    cd ${current_exec_path}/device$i
    cp ../../*.py .
    cp ../../*.sh .
    cp -r ../../src .
    cp -r ../../config .
    export RANK_ID=$i
    export DEVICE_ID=$i
	python ../../train.py --config /home/workspace/gnmt_v2/config/config.json > log_gnmt_network${i}.log 2>&1 &
    cd ${current_exec_path}
done
cd ${current_exec_path}
