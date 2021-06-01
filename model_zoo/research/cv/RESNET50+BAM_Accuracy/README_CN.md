# 说明

RESNET50+BAM网络精度调优提交，处理ImageNet2012数据集，目前得到的分类准确率top1精度76.85%，top5精度93.37%，其ckpt模型见百度网盘链接：https://pan.baidu.com/s/17P1UGCTbFwcYn8rX4S1XzQ ，提取码：ff8i。将初始学习率改成0.02后再重新训练，分类精度提高，得到的分类准确率top1精度77.14%，top5精度93.49%，对应的.ckpt文件见百度云链接：https://pan.baidu.com/s/1yo4BDcy5gcSJU9AXbvefAQ ，提取码：t0tf。

# 运行训练实例

Ascend单卡：python train.py --device_id=0 > train.log 2>&1 &。Ascend多卡：bash run_train.sh [RANK_TABLE_FILE] imagenet。

# 运行测试示例

Ascend环境：python eval_all_ckpt.py --checkpoint_path ./ckpt_0 > ./eval.log 2>&1 &。

# 训练参数

见src文件夹下的config.py文件。

# 训练过程loss值及时间

见train.log文件。