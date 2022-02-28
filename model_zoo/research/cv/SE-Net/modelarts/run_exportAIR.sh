
#!/bin/bash


code_dir=${1}
ckpt=${2}
# python ${code_dir}/train.py --net=se-resnet50  --dataset=imagenet2012  --dataset_path=${data_dir}
python ${code_dir}/export.py --ckpt_file /cache/result/${ckpt} --batch_size 1 --file_format 'AIR'



