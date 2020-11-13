model=$1
sshpass -p mindspore@123 scp -P 2222 ../models/${model} test@114.116.222.215:/home/test/hgq/
sshpass -p mindspore@123 scp -P 2222 ../../build/src/lib*.so test@114.116.222.215:/home/test/hgq/
sshpass -p mindspore@123 scp -P 2222 ../../build/tools/benchmark/benchmark test@114.116.222.215:/home/test/hgq/
echo "done"
