#!/bin/bash

SCRIPT_PATH=$(cd `dirname $0`; pwd)
MS_PATH=$(pip show mindspore | grep Location | awk '{ print $2 }')

echo "SCRIPT_PATH = $SCRIPT_PATH"
echo "MS_PATH     = $MS_PATH"

cd $SCRIPT_PATH

rm -rf lenet

#export VLOG_v=50001

sed -i 's/^    clean_tdt_channel()/    #clean_tdt_channel()/g' ${MS_PATH}/mindspore/train/model.py
sed -i 's/^                    obj._reset_acc_grads()/                    #obj._reset_acc_grads()/g' ${MS_PATH}/mindspore/train/model.py

export MS_ENABLE_TFT='{TRE:1}'

export HCCL_DETERMINISTIC=true
export ASCEND_LAUNCH_BLOCKING=1

export MS_DEV_RUNTIME_CONF='high_performance_mode:false'

export MS_ENABLE_CKPT_D2H_ASYNC=1

# https://gitee.com/mindspore/mindspore/pulls/70862


python tre_train.py

