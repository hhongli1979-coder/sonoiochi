echo "============================================================================================"
echo "| if you want to run this model in distributed manner,you can :                            |"
echo "|         bash run.sh 1 rank_size lr    (rank_size = [2,4,8],lr is float type              |"		 	
echo "|         for example : bash run.sh 1 4 0.00005						 |"
echo "| if you want to run this model on a signel AI card,you can 				 |"
echo "|         bash run.sh 0 device_id lr    (device_id = [0,1,2,3,4,5,6,7],lr is float type	 |"
echo "|         For example: bash run.sh 0 5 0.00005                                             |"
echo "============================================================================================"

set -e
EXEC_PATH=$(pwd)
distribution_flag=$1
data_url=$4
pre_model=$5
train_url=$6

if [[ ${distribution_flag} == 1 ]];then
	RANK_SIZE=$2
	export RANK_TABLE_FILE=${EXEC_PATH}/script/rank_${RANK_SIZE}p.json
	export RANK_SIZE=${RANK_SIZE}
	lr=$3

	for((i=0;i<${RANK_SIZE};i++))
	do 
		rm -rf device$i
		mkdir device$i 
		cp ./datas/resnet50_1_2v.ckpt ./device$i
		cp -r ./src ./device$i 
		cp train.py ./device$i
		cd ./device$i
		export DEVICE_ID=$i
		export RANK_ID=$i
		python3 -u train.py --is_modelarts NO --lr ${lr} --data_url ${data_url} --pretrained_model ${pre_model} --train_url ${train_url}  > output.log 2>&1 &
		cd ../
	done
else 	
	rm -rf output
	mkdir output
	
	device_id=$2
	lr=$3
	python3 -u train.py --is_modelarts NO --distribution_flag NO --device_id ${device_id} --lr ${lr} --data_url ${data_url} --pretrained_model ${pre_model} --train_url ${train_url}> output/output.log 2>&1 &
fi 
