# 目录

- [目录](#目录)
- [SiamRPN描述](#SiamRPN描述)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [ModelZoo主页](#modelzoo主页)

<!-- /TOC -->

# SiamRPN描述

Siam-RPN提出了一种基于RPN的孪生网络结构。由孪生子网络和RPN网络组成，它抛弃了传统的多尺度测试和在线跟踪，从而使得跟踪速度非常快。

在VOT实时跟踪挑战上达到了最好的效果，速度最高160fps。

论文：[High Performance Visual Tracking with Siamese Region Proposal Network](http://openaccess.thecvf.com/content_cvpr_2018/papers/Li_High_Performance_Visual_CVPR_2018_paper.pdf)

# 模型架构

此网络由Siamese Network和Region Proposal Network两部分组成。前者用来提取特征，后者用来产生候选区域。

其中，RPN子网络由两个分支组成，一个是用来区分目标和背景的分类分支，另外一个是微调候选区域的回归分支。整个网络实现了端到端的训练。

# 数据集

使用的数据集：VID和youtube数据集为训练集，VOT2015和OTB2015为测试集

- 数据集大小：150.1G
	- 训练集：146G
	- 测试集：4.1G
- 数据格式：图像和json文件以及kpl文件
- 注意：数据路径存放在train_siamrpn.py

# 环境要求

- 硬件（Ascend）
	- 使用Ascend处理器来搭建硬件环境。

- 获取基础镜像
    - [Ascend Hub](https://ascend.huawei.com/ascendhub/#/home)

- 安装[MindSpore](https://www.mindspore.cn/install)。

- 下载数据集VID和youtube数据集训练
- 下载VOT2015和OTB2015数据集测试



- 要求安装第三方库：

	lmdb
	fire
	opencv-python
	panda
	sklearn
	tensorboardX
	tqdm
	matplotlib

# 快速入门

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练



#在Ascend上运行

	#单机训练

	python train_siamrpn.py --checkpoint_path /PATH/CHECKPOINT --train_path /PATH/TRAIN

	#多卡训练

	python train_siamrpn.py --checkpoint_path /PATH/CHECKPOINT --train_path /PATH/TRAIN --is_parallel True





# ModelZoo主页

 请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo)。