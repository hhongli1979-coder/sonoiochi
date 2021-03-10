# 介绍

Single-Path-NAS网络精度调优提交，处理ImageNet2012数据集，可以边训练边测试。目前top1精度72.67%，top5精度90.7%。ckpt模型文件见百度网盘链接：https://pan.baidu.com/s/1e36O4lH_flQjyZBB9BO2og ，提取码：k15h。

# 训练

从头训练：单卡python train.py --dataset_name imagenet --device_id 0，多卡bash ./scripts/run_train.sh [RANK_TABLE_FILE] imagenet;导入训练好的模型继续训练：python train.py --dataset_name imagenet --device_id 0 -p --weight_path checkpoint/epoch\:\ 146_top_1_accuracy\:\ 70.83%_model_checkpoint.ckpt。

# 测试

python train.py --dataset_name imagenet --device_id 0 -p --weight_path checkpoint/epoch\:\ 146_top_1_accuracy\:\ 70.83%_model_checkpoint.ckpt -e。

# 超参

见./src/config.py。

# 训练过程及测试精度

见./log。