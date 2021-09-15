bash build.sh
# 运行主程序 参数意思分别为：
label_name=$1
model_path=$2
zj_list_path=$3
jk_list_path=$4
dis_list_path=$5

nohup ./build/resnet ${label_name} ${model_path} ${zj_list_path} ${jk_list_path} ${dis_list_path} &
