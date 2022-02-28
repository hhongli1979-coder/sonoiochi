val_path=$1
input_path=$2


if [ ! -d ${input_path} ];then
	mkdir ${input_path}
fi
find ${val_path} -name "*.JPEG" | xargs -i cp {} ${input_path}
