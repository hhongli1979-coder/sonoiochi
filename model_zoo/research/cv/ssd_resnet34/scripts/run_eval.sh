if [ $# != 5 ]
then
    echo "Using: sh scripts/run_eval.sh [DEVICE_ID] [DATASET] [DATASET_PATH] [CHECKPOINT_PATH] [MINDRECORD_PATH]"
    exit 1
fi

get_real_path(){
    if [ "${1:0:1}" == "/" ]; then
        echo "$1"
    else
        echo "$(realpath -m $PWD/$1)"
    fi
}

PATH1=$(get_real_path $3)
PATH2=$(get_real_path $4)
PATH3=$(get_real_path $5)

if [ ! -d $PATH1 ]
then
    echo "error: DATASET_PATH=$PATH1 is not a dictionary."
    exit 1
fi

if [ ! -f $PATH2 ]
then
    echo "error: CHECKPOINT_PATH=$PATH2 is not a file."
    exit 1
fi

if [ ! -d $PATH3 ]
then
    echo "error: MINDRECORD_PATH=$PATH3 is not a dictionary."
    exit 1
fi

ulimit -u unlimited
export DEVICE_NUM=1
export DEVICE_ID=$1
export RANK_SIZE=$DEVICE_NUM
export RANK_ID=0

if [ -d "eval" ];
then
    rm -rf ./eval
fi
mkdir ./eval
cp ./eval.py ./eval
cp -r ./src ./eval
cd ./eval || exit
env > env.log
echo "start evaluation for device $DEVICE_ID"
python eval.py --data_url $PATH1 --dataset $2 --device_id $1 --run_platform Ascend --checkpoint_path $PATH2 --mindrecord $PATH3 &> log &
cd ..