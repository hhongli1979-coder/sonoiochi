if [ $# != 1 ]
then
    echo "usage: sh setup_make.sh [net_run_path]"
    exit 1
fi
cd $1'/scripts'
mkdir ./model
cp device0/outputs/*/*.ckpt ./model
cd ../dependency/centernet/src/lib/external;
python setup.py install;
make;
cd $1'/dependency/evaluate'
python setup.py install
cd $1'/scripts'
mkdir -p ./output/centerface