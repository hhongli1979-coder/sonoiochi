ulimit -u unlimited

BASEPATH=$(cd "`dirname $0`" || exit; pwd)
export PYTHONPATH=${BASEPATH}:$PYTHONPATH
export DEVICE_ID=7

python ${BASEPATH}/../eval.py > --ckpt_path $1 ./eval.log 2>&1 &
