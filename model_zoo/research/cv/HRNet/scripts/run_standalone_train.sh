if [ $# != 5 ] && [ $# != 6 ]
then
    echo "Using: sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [PRETRAINED_CKPT_PATH] [EVAL_CALLBACK]"
    echo "or" 
    echo "Using: sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [RESUME_CKPT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]"
    exit 1
fi

get_real_path(){
    if [ "${1:0:1}" == "/" ]; then
        echo "$1"
    else
        echo "$(realpath -m $PWD/$1)"
    fi
}

PATH1=$(get_real_path $2)    # dataset_path
PATH2=$(get_real_path $3)    # train_output_path 
PATH3=$(get_real_path $4)    # pretrained or resume ckpt_path

if [ ! -d $PATH1 ]
then
    echo "error: DATASET_PATH=$PATH1 is not a directory."
    exit 1
fi

if [ ! -d $PATH2 ]
then
    echo "error: TRAIN_OUTPUT_PATH=$PATH2 is not a directory."
fi

if [ ! -f $PATH3 ] && [ $# == 5 ]
then
    echo "error: PRETRAINED_CKPT_PATH=$PATH3 is not a file."
    exit 1
fi

if [ ! -f $PATH3 ] && [ $# == 6 ]
then
    echo "error: RESUME_CKPT_PATH=$PATH3 is not a file."
fi

ulimit -u ulimited
export DEVICE_NUM=1
export DEVICE_ID=$1
export RANK_ID=0
export RANK_SIZE=1

if [ -d "./train"]
then
    rm -rf ./train
    echo "Remove dir ./train."
fi
mkdir ./train
echo "Create a dir ./train."
cp ./train.py ./train
cp -r ./src ./train
cd ./train || exit
echo "Start training for device $DEVICE_ID"
env > env.log
if [ $# == 5 ]
then
    python train.py --data_url $PATH1 --train_url $PATH2 --modelarts False --run_distribute False --device_target Ascend --lr 0.0015 --lr_power 4e-10 --pretrained $PATH3 --begin_epoch 0 --end_epoch 1000 --eval_callback $5 &> log &
else
    python train.py --data_url $PATH1 --train_url $PATH2 --modelarts False --run_distribute False --device_target Ascend --lr 0.0015 --lr_power 4e-10 --resume $PATH3 --begin_epoch $5 --eval_callback $6 &> log &
fi
cd ..

