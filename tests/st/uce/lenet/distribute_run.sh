#!/bin/bash

if [ $# -gt 0 ]; then
  export EXEC_MODE=PYNATIVE
fi

### ascend deterministic
export HCCL_DETERMINISTIC=true
export ASCEND_LAUNCH_BLOCKING=1
export TE_PARALLEL_COMPILER=1
# mindspore.set_context(deterministic="ON")
# CLOSE dataset shuffle
# set fixed seed (include mindspore and numpy)

LOG_PATH="ascend_log"
export ASCEND_PROCESS_LOG_PATH=`pwd`/${LOG_PATH}
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_GLOBAL_EVENT_ENABLE=0

export ASCEND_RT_VISIBLE_DEVICES=2,3
export MS_DEV_DUMP_IR_PASSES="silent_check_v2,graph_build"

# export HCCL_EXEC_TIMEOUT=8
export MS_ENABLE_TFT="{TTP:1,UCE:1}"
export MINDIO_FOR_MINDSPORE=1

# NOTE: environment variable `NPU_ASD_ENABLE` is set in python script

rm -rf ${LOG_PATH}
rm -rf ms_graphs
rm -rf worker_*.log ttp_checkpoints logs

export DISTRIBUTE_TRAIN=1

# export VLOG_v='(30000,)'
export ENABLE_DEBUG_UCE=1
# export ENABLE_SET_ERROR=1

# msrun --worker_num=2 --local_worker_num=2 --master_addr=127.0.0.1 --master_port=10969 --join=True python "$@"
msrun --worker_num=2 --local_worker_num=2 --master_addr=127.0.0.1 --master_port=10969 --join=True python -u lenet.py ./dataset/train/
