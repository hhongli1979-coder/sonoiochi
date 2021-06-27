
if [ $# != 3 ]
then
    echo "Usage: sh run_distribute_trainsrresnet.sh [DEVICE_NUM] [DISTRIBUTE] [RANK_TABLE_FILE]"
    exit 1
fi

echo "After running the script, the network runs in the background. The log will be generated in LOGx/log.txt"

export RANK_SIZE=$1
export DISTRIBUTE=$2
export RANK_TABLE_FILE=$3

for((i=0;i<RANK_SIZE;i++))
do
        export DEVICE_ID=$i
        rm -rf ./srgan$i
        mkdir ./srgan$i
        cp -r ../src ./srgan$i
        cp -r ../*.py ./srgan$i
        cd ./srgan$i || exit
        export RANK_ID=$i
        echo "start training for rank $i, device $DEVICE_ID"
        env > env.log
        if [ $# == 3 ]
        then
                python train.py --run_distribute=$DISTRIBUTE --device_num=$RANK_SIZE --device_id=$DEVICE_ID  &> log &
        #echo "1"
        fi
        cd ..
done
