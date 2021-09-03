
#!/bin/bash


code_dir=${1}
data_dir=${2}
pre_trained=${3}

if [ "$pre_trained" = "false" ];then
python ${code_dir}/train.py --net=se-resnet50  --dataset=imagenet2012  --dataset_path=${data_dir}
else
python ${code_dir}/train.py --net=se-resnet50  --dataset=imagenet2012  --dataset_path=${data_dir}  --pre_trained=/cache/result/${pre_trained}
fi

# python ${code_dir}/export.py --ckpt_file /cache/result/senet_imagenet.ckpt --batch_size 1 --file_format 'AIR'



