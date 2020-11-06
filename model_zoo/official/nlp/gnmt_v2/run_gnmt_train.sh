ulimit -u unlimited
export DEVICE_NUM=1
export DEVICE_ID=4
export RANK_ID=0
export RANK_SIZE=1

if [ -d "train" ];
then
    rm -rf ./train
fi
mkdir ./train
cp *.py ./train
cp *.sh ./train
cp -r src ./train
cp -r config ./train
cd ./train || exit
echo "start training for device $DEVICE_ID"
env > env.log
python train.py --config /home/workspace/gnmt_v2/config/config.json > log_gnmt_network.log 2>&1 &
cd ..




