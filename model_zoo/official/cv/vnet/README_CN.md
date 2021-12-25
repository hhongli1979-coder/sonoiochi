# 目录

<!-- TOC -->

- [目录](#目录)
- [VNet描述](#vnet描述)
    - [描述](#描述)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [特性](#特性)
    - [混合精度](#混合精度)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [脚本说明](#脚本说明)
    - [脚本及样例代码](#脚本及样例代码)
    - [脚本参数](#脚本参数)
    - [训练过程](#训练过程)
        - [用法](#用法)
            - [Ascend处理器环境运行](#ascend处理器环境运行)
        - [结果](#结果)
            - [Ascend处理器环境运行](#ascend处理器环境运行-1)
    - [评估过程](#评估过程)
        - [用法](#用法-1)
            - [Ascend处理器环境运行](#ascend处理器环境运行-2)
        - [结果](#结果-1)
            - [训练准确率](#训练准确率)
- [模型描述](#模型描述)
    - [性能](#性能)
        - [评估性能](#评估性能)
- [ModelZoo主页](#modelzoo主页)

<!-- /TOC -->

# Vnet描述

## 描述

VNet适用于医学图像分割，使用3D卷积，能够处理3D MR图像数据，能够端到端地分割目标。设计了独特的V型结构，借用了UNet从压缩路径叠加特征图，从而补充损失信息。损失函数使用Dice损失函数，可以平衡前景体素和背景体素之间的不平衡。

有关网络详细信息，请参阅[论文][1]`F Milletari, Navab N, Ahmadi S A. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation[C]// 2016 Fourth International Conference on 3D Vision (3DV). IEEE, 2016.`

# 模型架构

3D卷积神经网络，可以端到端地分割MRI体积：

- 整体网络结构借鉴UNet的U型结构，从压缩路径叠加特征图来补充损失信息。
- 使用3D卷积算子，并且采用ResNet的短路连接方式构建3D ResBlock。
- 损失函数使用Dice损失函数。
- 实验证明该网络可以在数据集PROMISE 2012上达到不错的分割效果。

# 数据集

数据集使用前列腺MRI分割数据集（[PROMISE 2012][2]）。PROMISE 2012数据集共包含80张MR图像，其中50张带有GT，其余30张没有GT。

训练集：随机选取40张带有GT的MR图像。

测试集：其余10张带有GT的MR图像。

- 下载数据集。
- 数据集结构

```shell
.
└──data
    ├── TrainData               # 训练数据集
    │   ├── gt
    │	│	├── Case00_segmentation.mhd
    │   │   ├── Case00_segmentation.raw
    │   │   ...
    │   └── img
    │   	├── Case00.mhd
    │   	├── Case00.raw
    │   	...
   	└── TestData                # 测试数据集
     	├── Case00.mhd
        ├── Case00.raw
        ...
       
```

# 特性

## 混合精度

采用[混合精度][6]的训练方法使用支持单精度和半精度数据来提高深度学习神经网络的训练速度，同时保持单精度训练所能达到的网络精度。混合精度训练提高计算速度、减少内存使用的同时，支持在特定硬件上训练更大的模型或实现更大批次的训练。
以FP16算子为例，如果输入数据类型为FP32，MindSpore后台会自动降低精度来处理数据。用户可打开INFO日志，搜索“reduce precision”查看精度降低的算子。

# 环境要求

- 硬件（Ascend）
    - 准备Ascend处理器搭建硬件环境。
- 框架
    - [MindSpore](https://www.mindspore.cn/install)
- 如需查看详情，请参见如下资源：
    - [MindSpore教程](https://www.mindspore.cn/tutorials/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/docs/api/zh-CN/master/index.html)
- 生成config json文件用于多卡训练。
    - [简易教程](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools)
    - 详细配置方法请参照[官网教程](https://www.mindspore.cn/tutorials/zh-CN/master/intermediate/distributed_training/distributed_training_ascend.html#id3)。

# 快速入门

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练和评估：

- 运行前准备

修改配置文件`src/config.py`，特别是要修改正确的[数据集](#数据集)路径。

```python
from easydict import EasyDict as edict
vnet_cfg = edict(
    {
        'task': 'promise12',
        'fold': 0,
        # data setting
        'dirTrainImage': '',                            #训练数据图像
        'dirTrainLabel': '',                       		#训练数据真实标签
        'dirTestImage': '',
        'dirTestLabel': '',
        'dirInferImage': '',
        'dirResult': 'results/infer',     				#模型参数保存地址
        'dirPredictionImage': 'results/prediction', 	#预测图像保存地址
        'ckpt_path': ' ',
        'split_train_list': '/root/vnet/5_fold/0_train.csv',   	#训练数据列表
        'split_test_list': '/root/vnet/5_fold/0_val.csv',		#测试数据列表
        'normDir': False,
        'dstRes': [1, 1, 1.5],
        'VolSize': [128, 128, 64],
        # training setting
        'batch_size': 4,
        'epochs': 300,
        'lr': 0.001,
        'weight_decay': 1e-4,
        'momentum': 0.99,
        'warmup_step': 120,
        'warmup_ratio': 0.3,
    }
)

```

- Ascend处理器环境运行

在VNet原始论文的基础上，我们在PROMISE 2012数据集上训练以及测试，其中40张用于训练，10张用于测试。

运行以下训练脚本配置单卡训练参数：

```bash
# 进入根目录
cd vnet/

# 运行单卡训练
# DEVICE_ID: Ascend处理器的id，需用户指定
sh scripts/train_standalone.sh DEVICE_ID
```

运行一下训练脚本配置多卡训练参数：

```bash
cd vnet/scripts

# 运行2卡或4卡训练
# hccl.json: Ascend配置信息，需用户自行配置，与八卡不同，详见官网教程
# DEVICE_NUM应与train_distribute.sh中修改device_ids的长度相同
# 需进入train_distribute.sh 修改device_ids=(id1 id2) 或 device_ids=(id1 id2 id3 id4)
sh train_distribute.sh hccl.json DEVICE_NUM
```

评估步骤如下：

```bash
# 进入根目录
cd vnet/

# 评估VNet在PROMISE 2012数据集上的表现
# DEVICE_ID: Ascend处理器id
# 需进入src/config.py 修改ckpt_path
sh scripts/eval.sh DEVICE_ID CKPT_FILE
```

# 脚本说明

## 脚本及样例代码

```shell
.
├── scripts
│   ├── eval.sh                              		# 测试脚本
│   ├── train_distribute.sh                         # 多卡（2卡/4卡）并行训练脚本
│   └── train_standalone.sh                         # 单卡训练脚本
├── src
│   ├── config.py                                   # 训练参数配置文件
│   ├── dataset.py                                  # 加载训练数据集
│   ├── data_manager.py                             # 加载MR图像
│   ├── vnet.py                                 	# VNet模型文件
│   └── utils.py                            		# 模型功能函数
│
├── eval.py                                   		# PROMISE 2012数据集测试脚本
├── train.py                                        # 训练脚本
└── README.md
```

## 脚本参数

默认训练配置

```bash
'dstRes': [1, 1, 1.5],								# 体素间距
'VolSize': [128, 128, 64],							# 输入图像体积
'batch_size': 4,									# batch size
'epochs': 300,										# 总训练epoch数
'lr': 0.001,										# 训练学习率
'weight_decay': 1e-4,								# 权重衰减
'momentum': 0.99,									# 动量
'warmup_step': 120,									# warm up步数
'warmup_ratio': 0.3,								# warm up学习率占比
```

## 训练过程

### 用法

#### Ascend处理器环境运行

```bash
# trian_standalone.sh
python3 train.py \
          --device_target Ascend \
          --device_id "$DEVICE_ID"  > train_standalone_log.log 2>&1 &
```

```bash
# train_distribute.sh

# distributed devices id
device_ids=(4 5)

for ((i = 0; i < ${DEVICE_NUM}; i++)); do
  export DEVICE_ID=${device_ids[i]}
  export RANK_ID=$i
  rm -rf ./train_parallel$i
  mkdir ./train_parallel$i
  cp ../*.py ./train_parallel$i
  cp *.sh ./train_parallel$i
  cp -r ../src ./train_parallel$i
  cd ./train_parallel$i || exit
  echo "start training for rank $RANK_ID, device $DEVICE_ID"
  env >env.log
  python3 train.py \
    --device_target Ascend \
    --device_id $DEVICE_ID \
    --run_distribute 1  > train_distribute.log 2>&1 &
  cd ..
done
```

### 结果

#### Ascend处理器环境运行

```bash
# 单卡训练结果
epoch: 1 step: 39451, loss is 4.6629214
epoch time: 4850141.061 ms, per step time: 122.941 ms
epoch: 2 step: 39451, loss is 3.6382508
epoch time: 4148247.801 ms, per step time: 105.149 ms
epoch: 3 step: 39451, loss is 2.9592063
epoch time: 4146129.041 ms, per step time: 105.096 ms
epoch: 4 step: 39451, loss is 3.6300964
epoch time: 4128986.449 ms, per step time: 104.661 ms
epoch: 5 step: 39451, loss is 2.9682
epoch time: 4117678.376 ms, per step time: 104.374 ms
epoch: 6 step: 39451, loss is 3.2115498
epoch time: 4139044.713 ms, per step time: 104.916 ms
...
```

```bash
# 分布式训练结果（2P）
epoch: 1 step: 4931, loss is 8.716646
epoch time: 1215603.837 ms, per step time: 246.523 ms
epoch: 2 step: 4931, loss is 3.6822505
epoch time: 1038280.276 ms, per step time: 210.562 ms
epoch: 3 step: 4931, loss is 1.8040423
epoch time: 1033455.542 ms, per step time: 209.583 ms
epoch: 4 step: 4931, loss is 1.6634097
epoch time: 1047134.763 ms, per step time: 212.357 ms
epoch: 5 step: 4931, loss is 1.369437
epoch time: 1053151.674 ms, per step time: 213.578 ms
epoch: 6 step: 4931, loss is 1.3599608
epoch time: 1064338.712 ms, per step time: 215.846 ms
...
```

## 评估过程

### 用法

#### Ascend处理器环境运行

```bash
# 进入根目录
cd vnet/

# 评估VNet在PROMISE 2012数据集上的表现
# DEVICE_ID: Ascend处理器id
# 需进入src/config.py 修改ckpt_path
sh scripts/eval.sh DEVICE_ID CKPT_FILE
```

测试脚本示例如下：

```bash
# eval.sh
# ${DEVICE_ID}: Ascend处理器id
# eval.log：保存的测试结果
python3 eval.py \
          --device_target Ascend \
          --dev_id "${DEVICE_ID}" > eval.log 2>&1 &
```

### 结果

运行适用的训练脚本获取结果。要获得相同的结果，请按照快速入门中的步骤操作。

#### 训练准确率

> 注：该部分展示的是Ascend单卡训练结果。

- 在PROMISE 2012上的评估结果

| **网络** | Avg. Dice | Avg. Hausdorff distance |
| :----------: | :-----: | :----: |
| Vnet(MindSpore版本) | 98.57%| 98.47%  |
| Vnet(PyTorch版本) | 85.31% | 10.59 |

# 模型描述

## 性能

### 评估性能

| 参数 | Ascend 910|
| -------------------------- | -------------------------------------- |
| 模型版本 | VNet |
| 资源 | Ascend 910 |
| 上传日期 | 2021-05-16 |
| MindSpore版本 | 1.1.1 |
| 数据集 | PROMISE 2012 |
| 训练参数 | epoch = 300, batch_size = 4, lr = 0.001 |
| 优化器 | Adam |
| 损失函数 | Dice损失函数 |
| 输出 | 预测体积 |
| 损失 |  |
| 性能 | 369,144,120.56 ms（单卡）<br>  85,369,778.48 ms（八卡） |
| 脚本 | [链接](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/research/cv/LightCNN) |

# ModelZoo主页

 请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo)。

[1]: https://arxiv.org/abs/1606.04797
[2]: https://promise12.grand-challenge.org/Download/
[]: 

