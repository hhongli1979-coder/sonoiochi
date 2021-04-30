ulimit -u unlimited
export DEVICE_NUM=1
export DEVICE_ID=0
export RANK_SIZE=1
export RANK_ID=0

if [ $# == 0 ];
then
    echo "python eval.py &> eval.log &"
    python eval.py &> eval.log &
elif [ $# == 2 ];
then
    echo "python eval.py --checkpoint_path=[CHECKPOINT_PATH] --dictionary=[ID2WORD_DICTIONARY] &> eval.log &"
    python eval.py --checkpoint_path=$1 --dictionary=$2 &> eval.log &
else
    echo "Usage1: sh run_eval.sh"
    echo "Usage2: sh run_eval.sh [CHECKPOINT_PATH] [ID2WORD_DICTIONARY]"
fi 