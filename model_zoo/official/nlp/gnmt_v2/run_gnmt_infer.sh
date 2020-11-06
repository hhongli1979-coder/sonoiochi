ulimit -u unlimited
export DEVICE_NUM=1
export DEVICE_ID=5
export RANK_ID=0
export RANK_SIZE=1

if [ -d "eval" ];
then
    rm -rf ./eval
fi
mkdir ./eval
cp *.py ./eval
cp *.sh ./eval
cp -r src ./eval
cp -r config ./eval
cd ./eval || exit
echo "start eval for device $DEVICE_ID"
env > env.log
python eval.py --config /home/workspace/gnmt_v2/config/config_test.json --vocab /data0/zjcarthur/wmt16_de_en/vocab.bpe.32000 --bpe_codes /data0/zjcarthur/wmt16_de_en/bpe.32000 --test_tgt /data0/zjcarthur/wmt16_de_en/newstest2014.de >log_infer.log 2>&1 &

cd ..
