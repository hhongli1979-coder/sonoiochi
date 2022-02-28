## 目录

- [目录](#目录)
- [IRN描述](#IRN描述)
    - [概述](#概述)
    - [IRN论文](#IRN论文)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [脚本说明](#脚本说明)
- [脚本参数](#脚本参数)
- [脚本使用](#脚本使用)
    - [训练脚本用法](#训练脚本用法)
    - [评估脚本用法](#评估脚本用法)
    - [导出脚本用法](#导出脚本用法)
- [模型描述](#模型描述)
- [随机情况说明](#随机情况说明)
- [ModelZoo主页](#ModelZoo主页)

## IRN描述

### 概述

高分辨率数字图像通常被缩小以适应各种显示屏幕或节省存储和带宽成本，同时采用后放大来恢复原始分辨率或放大图像中的细节。

然而，典型的图像降尺度由于高频信息的丢失是一种非注入映射，这导致逆升尺度过程的不适定问题，并对从降尺度的低分辨率图像中恢复细节提出了巨大的挑战。简单地使用图像超分辨率方法进行放大会导致无法令人满意的恢复性能。

可逆重缩放网络 (IRN)从新的角度对缩小和放大过程进行建模来解决这个问题，即可逆双射变换，在缩小过程中使用遵循特定分布的潜在变量来捕获丢失信息的分布，这可以在很大程度上减轻图像放大的不适定性质,以生成视觉上令人愉悦的低分辨率图像。通过这种方式，通过网络将随机绘制的潜在变量与低分辨率图像反向传递，从而使放大变得易于处理。

本示例主要针对IRN提出的深度神经网络架构以及训练过程进行了实现。

### IRN论文

Mingqing Xiao, Shuxin Zheng, Chang Liu, Yaolong Wang, Di He, Guolin Ke, Jiang Bian, Zhouchen Lin, and Tie-Yan Liu. 2020. Invertible Image Rescaling. In European Conference on Computer Vision (ECCV).

## 模型架构

![1](./figures/architecture.jpg)


## 数据集

本示例使用[DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)，其目录结构如下：

```bash
DIV2K_data
├── DIV2K_train_HR/                 # 训练集数据
└── DIV2K_valid_HR/                 # 测试集数据
```

## 环境要求

- 硬件
    - 准备Ascend处理器搭建硬件环境。如需试用昇腾处理器，请发送[申请表](https://obs-9be7.obs.cn-east-2.myhuaweicloud.com/file/other/Ascend%20Model%20Zoo体验资源申请表.docx)至ascend@huawei.com，审核通过即可获得资源。
- 框架
    - [MindSpore](https://www.mindspore.cn/install/)
- 如需查看详情，请参见如下资源：
    - [MindSpore教程](https://www.mindspore.cn/tutorial/training/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/zh-CN/master/index.html)

## 快速入门

完成计算设备和框架环境的准备后，开发者可以运行如下指令对本示例进行训练和评估。

- Ascend处理器环境运行

```bash
# 8卡分布式训练
用法：bash run_distribute_train.sh [RANK_TABLE_FILE] 

# 单卡训练
用法：bash run_standalone_train.sh 

# 单卡评估
用法：bash run_eval.sh 
```

分布式训练需要提前创建JSON格式的HCCL配置文件。

具体操作，请参见[hccn_tools](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools)中的说明。

## 脚本说明

```bash
.
├── export.py                       # 导出网络
├── mindspore_hub_conf.py           # MindSpore Hub配置
├── README.md                       # 说明文档
├── run_distribute_train.sh         # Ascend处理器环境多卡训练脚本
├── run_eval.sh                     # Ascend处理器环境评估脚本
├── run_standalone_train.sh         # Ascend处理器环境单卡训练脚本
├── src
│   ├── config.py                   # 模型训练/测试配置文件
│   ├── dataset
│   │   ├── autoaugment
│   │   │   ├── aug.py              # AutoAugment策略
│   │   │   ├── aug_test.py         # AutoAugment策略测试及可视化
│   │   │   ├── ops
│   │   │   │   ├── crop.py         # RandomCrop算子
│   │   │   │   ├── cutout.py       # RandomCutout算子
│   │   │   │   ├── effect.py       # 图像特效算子
│   │   │   │   ├── enhance.py      # 图像增强算子
│   │   │   │   ├── ops_test.py     # 算子测试及可视化
│   │   │   │   └── transform.py    # 图像变换算子
│   │   │   └── third_party
│   │   │       └── policies.py     # AutoAugment搜索得到的“好策略”
│   │   └── cifar10.py              # Cifar10数据集处理
│   ├── network
│   │   └── wrn.py                  # Wide-ResNet模型定义
│   ├── optim
│   │   └── lr.py                   # Cosine学习率定义
│   └── utils                       # 初始化日志格式等
├── test.py                         # 测试网络
└── train.py                        # 训练网络
```

## 脚本参数

在[/src/options/train/train_IRN_x4.yml](./src/options/train/train_IRN_x4.yml)中可以配置训练参数、数据集路径等参数。

```python

datasets:
  train:
    name: DIV2K
    mode: LQGT
    dataroot_GT: ./DIV2K_data/DIV2K_train_HR # path to training HR images
    dataroot_LQ: ~ # path to training reference LR images, not necessary, if not provided, LR images will be generated in dataloader

    use_shuffle: true
    n_workers: 6  # per GPU
    batch_size: 8
    GT_size: 144
    use_flip: true
    use_rot: true
    color: RGB

  val:
    name: val_DIV2K
    mode: LQGT
    dataroot_GT: ./DIV2K_data/DIV2K_valid_HR # path to validation HR images
    dataroot_LQ: ~ # path to validation reference LR images, not necessary, if not provided, LR images will be generated in dataloader

#### network structures

network_G:
  which_model_G:
      subnet_type: DBNet
  in_nc: 3
  out_nc: 3
  block_num: [8, 8]
  scale: 4
  init: xavier


#### path

path:
  pretrain_model_G: ~
  strict_load: true
  resume_state: ~

#### training settings: learning rate scheme, loss
train:
  lr_G: !!float 2e-4
  beta1: 0.9
  beta2: 0.999
  # niter: 500000
  epochs: 5001
  warmup_iter: -1  # no warm up

  lr_scheme: MultiStepLR
  lr_steps: [100000, 200000, 300000, 400000]
  lr_gamma: 0.5

  
  pixel_criterion_forw: l2
  pixel_criterion_back: l1

  manual_seed: 10
  
  val_freq: !!float 5e3

  lambda_fit_forw: 16.
  lambda_rec_back: 1
  lambda_ce_forw: 1
  weight_decay_G: !!float 1e-5
  gradient_clipping: 10


#### logger

logger:
  print_freq: 100
  save_checkpoint_freq: !!float 5e3
```

## 脚本使用


### 训练脚本用法


```bash
# python train.py -h
usage: train.py [--opt {yaml path}] [--device_target {Ascend,GPU,CPU}]
                [--device_num DEVICE_NUM] [--run_distribute RUN_DISTRIBUTE]


IRN for image rescaling.

optional arguments:
  -h, --help            show this help message and exit
  -opt                  Path of this configuration file.
  --device_target {Ascend,GPU,CPU}
                        Type of device(s) where the model would be deployed
                        to.
  --device_num DEVICE_NUM
                        The number of device(s) to be used for training.
  --run_distribute RUN_DISTRIBUTE
                        Whether to train the model in distributed mode or not.
```

### 评估脚本用法

对训练好的模型进行精度评估：

```bash
# python test.py -h
usage: val.py  [--opt {yaml path}] [--device_target {Ascend,GPU,CPU}]
               

AutoAugment for image classification.

optional arguments:
  -h, --help            show this help message and exit
  -opt                  Path of this configuration file.
  --device_target {Ascend,GPU,CPU}
                        Type of device(s) where the model would be deployed
                        to.
```

### 导出脚本用法

将训练好的模型导出为AIR、ONNX或MINDIR格式：

```bash
# python export.py -h
To be Updated
'''
usage: export.py [-h] [--device_id DEVICE_ID] --checkpoint_path
                 CHECKPOINT_PATH [--file_name FILE_NAME]
                 [--file_format {AIR,ONNX,MINDIR}]
                 [--device_target {Ascend,GPU,CPU}]

WRN with AutoAugment export.

optional arguments:
  -h, --help            show this help message and exit
  --device_id DEVICE_ID
                        Device id.
  --checkpoint_path CHECKPOINT_PATH
                        Checkpoint file path.
  --file_name FILE_NAME
                        Output file name.
  --file_format {AIR,ONNX,MINDIR}
                        Export format.
  --device_target {Ascend,GPU,CPU}
                        Device target.
'''
```

## 模型描述

| 参数 | 单卡Ascend 910 | 八卡Ascend 910 |
|:---|:---|:---|
| 资源 | Ascend 910 | Ascend 910 |
| 上传日期 | 2021.06.21 | 2021.06.24 |
| MindSpore版本 | 1.2.0 | 1.2.0 |
| 训练数据集 | DIV2K | DIV2K |
| 训练参数 | epoch=200, batch_size=128 | epoch=200, batch_size=128, lr_max=0.8 |
| 优化器 | Momentum | Momentum |
| 输出 | 损失 | 损失 |
| 准确率 | 97.42% | 97.39% |
| 速度 | 97.73 ms/step | 106.29 ms/step |
| 总时长 | 127 min | 17 min |
| 微调检查点 | 50.1M（.ckpt文件) | 50.1M（.ckpt文件) |
| 脚本 | [IRN](./) | [IRN](./) |

## 随机情况说明

[train.py](./train.py)中设置了随机种子，以确保训练的可复现性。

## ModelZoo主页

请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo)。
