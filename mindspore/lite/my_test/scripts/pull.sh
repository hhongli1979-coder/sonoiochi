file=$1
sshpass -p mindspore@123 scp -P 3042 test@114.116.222.215:/home/test/hgq/log ./
sshpass -p mindspore@123 scp -P 3042 test@114.116.222.215:/home/test/hgq/${file}.tflite ./
sshpass -p mindspore@123 scp -P 3042 test@114.116.222.215:/home/test/hgq/${file}.prototxt ./
sshpass -p mindspore@123 scp -P 3042 test@114.116.222.215:/home/test/hgq/${file}.caffemodel ./
sshpass -p mindspore@123 scp -P 3042 test@114.116.222.215:/home/test/hgq/${file}.ms.bin ./
sshpass -p mindspore@123 scp -P 3042 test@114.116.222.215:/home/test/hgq/${file}.ms.out ./
mv ./${file}.tflite ../models
mv ./${file}.prototxt ../models
mv ./${file}.caffemodel ../models
mv ./${file}.ms.bin ../data/input/
mv ./${file}.ms.out ../data/output/
echo "done"
