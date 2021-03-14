# 介绍
FishNet99网络精度调优提交，处理ImageNet2012数据集。目前分类准确率top1：77.14%，top5：93.26%，由Ascend单卡、1.1.1版本的MindSpore训练所得，训练得到的.ckpt模型文件见百度云链接：https://pan.baidu.com/s/1ZtPnmAAI1ZYnLork5c5CLQ, 提取码：d3fk。将初始学习率改成0.05后再训练模型，得到最高分类准确率top1：78.22%，top5：94.06%，模型见百度网盘https://pan.baidu.com/s/1ly5FGarWZLWTY7fD_tFzOA，提取码：7ok4。

# 训练
Ascend单卡：python train.py --device_id=0 > log 2>&1 &。Ascend多卡：bash ./scripts/run_train.sh [RANK_TABLE_FILE] imagenet。

# 测试
Ascend环境：python eval.py --checkpoint_path ./ckpt_0 > ./eval.log 2>&1 &。

# 最终的超参
./src/config.py。

# 训练过程loss
./log。
