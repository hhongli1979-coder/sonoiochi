echo "After running the script, the network runs in the background. The log will be generated in LOGx/log.txt"




rm -rf ./eval
mkdir ./eval
cp -r ../src ./eval
cp -r ../*.py ./eval
cd ./eval || exit

echo "start training for rank $i, device $DEVICE_ID"
env > env.log


python test.py 
echo "1"

cd ..