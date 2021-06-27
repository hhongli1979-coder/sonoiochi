
if [ $# != 3 ]
then
    echo "Usage: sh run_standalone_trainsrresnet.sh  [DEVICE_NUM][DISTRIBUTE] [DEVICE_ID]"
    exit 1
fi

echo "After running the script, the network runs in the background. The log will be generated in LOGx/log.txt"

export RANK_SIZE=$1
export DISTRIBUTE=$2
export DEVICE_ID=$3

rm -rf ./srgan
mkdir ./srgan
cp -r ../src ./srgan
cp -r ../*.py ./srgan
cd ./srgan || exit

echo "start training for rank $i, device $DEVICE_ID"
env > env.log
if [ $# == 3 ]
then
        python train.py --run_distribute=$DISTRIBUTE --device_id=$DEVICE_ID  > log 2>&1 &
echo "1"
fi
cd ..