# 介绍

Single-Path-NAS网络精度调优提交，处理ImageNet2012数据集，可以边训练边测试。目前top1精度73.41%，top5精度91.33%。ckpt模型文件见百度网盘链接：https://pan.baidu.com/s/156L4bIf1E2863Wx0Tc8j_w ，提取码：2laa。

# 训练

从头训练：单卡python train.py --dataset_name imagenet --device_id 0，多卡bash ./scripts/run_train.sh [RANK_TABLE_FILE] imagenet;导入训练好的模型继续训练：python train.py --dataset_name imagenet --device_id 0 -p --weight_path checkpoint/trained_model.ckpt。

# 测试

python train.py --dataset_name imagenet --device_id 0 -p --weight_path checkpoint/trained_model.ckpt -e。

# 超参

见./src/config.py。

# 训练过程及测试精度

见./log。