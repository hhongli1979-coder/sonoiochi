
#!/bin/bash


code_dir=${1}
data_dir=${2}
pre_trained=${3}
python ${code_dir}/train.py --net=se-resnet50  --dataset=imagenet2012  --dataset_path=${data_dir}  --pre_trained=/cache/result/${pre_trained}
# python ${code_dir}/export.py --ckpt_file /cache/result/senet_imagenet.ckpt --batch_size 1 --file_format 'AIR'



