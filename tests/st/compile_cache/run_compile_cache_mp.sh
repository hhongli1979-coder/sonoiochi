#!/bin/bash

export MS_ENABLE_GE=1
export MS_WORKER_NUM=8
export MS_SCHED_HOST=127.0.0.1
export MS_SCHED_PORT=8118

file_name=$1
cache_path=$2
log_name=$3
rank_table_path=$4
export GLOG_v=2

export MS_ROLE=MS_SCHED
python $file_name $cache_path &> scheduler.log &

export MS_ROLE=MS_WORKER
for ((i=0; i<$MS_WORKER_NUM; i++))
do
    export MS_NODE_ID=$i
    log_fullname=$log_name$i
    python $file_name $cache_path &> $log_fullname &
done
