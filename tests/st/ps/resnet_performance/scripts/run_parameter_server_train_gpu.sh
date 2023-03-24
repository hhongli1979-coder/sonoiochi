#!/bin/bash
# Copyright 2020-2021 Huawei Technologies Co., Ltd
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

if [ $# != 2 ] && [ $# != 3 ]
then 
    echo "Usage: bash run_distribute_train_gpu.sh [DATASET_PATH] [CONFIG_PATH] [PRETRAINED_CKPT_PATH](optional)"
    exit 1
fi

get_real_path(){
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

PATH1=$(get_real_path $1)
CONFIG_FILE=$(get_real_path $2)
# if [ $# == 3 ]
# then 
#     PATH2=$(get_real_path $3)
# fi


if [ ! -d $PATH2 ]
then 
    echo "error: DATASET_PATH=$PATH1 is not a directory"
    exit 1
fi 

if [ $# == 4 ] && [ ! -f $PATH2 ]
then
    echo "error: PRETRAINED_CKPT_PATH=$PATH2 is not a file"
    exit 1
fi


export MS_SCHED_NUM=1
export MS_WORKER_NUM=1
export MS_SERVER_NUM=1
export MS_SCHED_HOST=127.0.0.1
export MS_SCHED_PORT=8081
export DEVICE_NUM=$MS_WORKER_NUM
export RANK_SIZE=$MS_WORKER_NUM


MS_LOCAL_WORKER_NUM=$MS_WORKER_NUM
MS_LOCAL_SERVER_NUM=$MS_SERVER_NUM
LOCAL_SCHED=true

# Allow worker/server processes to create a large number of socket.
ulimit -n 40960
# export fusion=True

MY_ENV=$3
if [ "${MY_ENV}" == "111" ]; then
    # export fusion2=True
    export use_void=True
    export sink=True
elif [ "${MY_ENV}" == "011" ]; then
    export use_void=True
    export sink=True
elif [ "${MY_ENV}" == "001" ]; then
    export sink=True
elif [ "${MY_ENV}" == "110" ]; then
    # export fusion2=True
    export use_void=True
elif [ "${MY_ENV}" == "100" ]; then
    # export fusion2=True
    break
elif [ "${MY_ENV}" == "101" ]; then
    # export fusion2=True
    export sink=True
elif [ "${MY_ENV}" == "010" ]; then
    export use_void=True
else
    unset zpc
fi


if [ "${LOCAL_SCHED}" == "true" ]; then
    export MS_ROLE=MS_SCHED
    rm -rf ./sched
    mkdir ./sched
    cp ../config/*.yaml ./sched 
    cp ../*.py ./sched
    cp *.sh ./sched
    cp -r ../src ./sched
    cd ./sched || exit
    if [ $# == 3 ]
    then
        python train.py --run_distribute=True --device_num=$DEVICE_NUM --device_target="GPU" \
        --data_path=$PATH1 --parameter_server=True --config_path=$CONFIG_FILE --output_path './output' &> sched.log &
    fi

    # if [ $# == 3 ]
    # then
    #     python train.py --run_distribute=True --device_num=$DEVICE_NUM --device_target="GPU" \
    #     --data_path=$PATH1 --parameter_server=True --pre_trained=$PATH2 --config_path=$CONFIG_FILE --output_path './output' &> sched.log &
    # fi
    cd ..
fi

export MS_ROLE=MS_PSERVER
for((i=0;i<$MS_LOCAL_SERVER_NUM;i++));
do
    rm -rf ./server_$i
    mkdir ./server_$i
    cp ../config/*.yaml ./server_$i
    cp ../*.py ./server_$i
    cp *.sh ./server_$i
    cp -r ../src ./server_$i
    cd ./server_$i || exit
    if [ $# == 3 ]
    then
        python train.py --run_distribute=True --device_num=$DEVICE_NUM --device_target="GPU" \
        --data_path=$PATH1 --parameter_server=True --config_path=$CONFIG_FILE --output_path './output' &> server_$i.log &
    fi
        
    # if [ $# == 3 ]
    # then
    #     python train.py --run_distribute=True --device_num=$DEVICE_NUM --device_target="GPU" \
    #     --data_path=$PATH1 --parameter_server=True --pre_trained=$PATH2 \
    #     --config_path=$CONFIG_FILE --output_path './output' &> server_$i.log &
    # fi
    cd ..
done

export MS_ROLE=MS_WORKER
worker_pids=()
for((i=0;i<$MS_LOCAL_WORKER_NUM;i++));
do
    rm -rf ./worker_$i
    mkdir ./worker_$i
    cp ../config/*.yaml ./worker_$i 
    cp ../*.py ./worker_$i
    cp *.sh ./worker_$i
    cp -r ../src ./worker_$i
    cd ./worker_$i || exit
    if [ $# == 3 ]
    then
        python train.py --run_distribute=True --device_num=$DEVICE_NUM --device_target="GPU" \
        --data_path=$PATH1 --parameter_server=True --config_path=$CONFIG_FILE --output_path './output' &> worker_$i.log &
    fi

    # if [ $# == 3 ]
    # then
    #     python train.py --run_distribute=True --device_num=$DEVICE_NUM --device_target="GPU"\
    #     --data_path=$PATH1 --parameter_server=True --pre_trained=$PATH2 \
    #     --config_path=$CONFIG_FILE --output_path './output' &> worker_$i.log &
    # fi
    worker_pids[${i}]=`echo $!`
    cd ..
done

for((i=0; i<${MS_LOCAL_WORKER_NUM}; i++)); do
    wait ${worker_pids[i]}
    status=`echo $?`
    if [ "${status}" != "0" ]; then
        echo "[ERROR] train failed. Failed to wait worker_{$i}, status: ${status}"
        exit 1
    fi
done
exit 0
