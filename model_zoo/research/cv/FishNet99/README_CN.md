# 介绍

FishNet99网络精度调优提交，处理ImageNet2012数据集。

# 训练

Ascend单卡：python train.py --device_id=0 > log 2>&1 &。Ascend多卡：bash ./scripts/run_train.sh [RANK_TABLE_FILE] imagenet。

# 测试

Ascend环境：python eval.py --checkpoint_path ./ckpt_0 > ./eval.log 2>&1 &。

# 超参

./src/config.py。

# 训练过程loss

./log。