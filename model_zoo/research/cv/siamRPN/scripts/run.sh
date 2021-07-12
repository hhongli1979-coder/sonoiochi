#!/bin/bash
echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run.sh DATA_PATH RANK_SIZE"
echo "For example: bash run.sh /path/dataset 8"
echo "It is better to use the absolute path."
echo "=============================================================================================================="
DATA_PATH=$1
export DATA_PATH=${DATA_PATH}
RANK_SIZE=$2
EXEC_PATH=$(pwd)
test_dist_8pcs()
{
    export RANK_TABLE_FILE=${EXEC_PATH}/hccl_8p_01234567_127.0.0.1.json
    export RANK_SIZE=8
}

test_dist_2pcs()
{
    export RANK_TABLE_FILE=${EXEC_PATH}/rank_table_2pcs.json
    #echo "$RANK_TABLE_FILE"
    export RANK_SIZE=2
}


test_dist_${RANK_SIZE}pcs

#your_name="qinjx"
#echo $your_name
start_divice=0
#echo $start_divice+1
#echo $[$start_divice+$RANK_SIZE]
for((i=$start_divice+1;i<$[$start_divice+$RANK_SIZE];i++))
do
    rm -rf device$i
    mkdir device$i
    cp ./train_siamrpn.py ./net1.py ./loss.py ./data_loader1.py util.py generate_anchors.py ./device$i
    cd ./device$i
    export DEVICE_ID=$i
    export RANK_ID=$i
    echo "start training for device $i"
    env > env$i.log
    python3 train_siamrpn.py  --is_parallel=True &> log &
    cd ../
done
rm -rf device$start_divice
mkdir device$start_divice
cp ./train_siamrpn.py ./net1.py ./loss.py ./data_loader1.py util.py generate_anchors.py ./device$start_divice
cd ./device$start_divice
export DEVICE_ID=$start_divice
export RANK_ID=$start_divice
echo "start training for device $start_divice"
env > env$start_divice.log
python3 train_siamrpn.py --is_parallel=True &> log &
if [ $? -eq 0 ];then
    echo "training success"
else
    echo "training failed"
    exit 2
fi
cd ../