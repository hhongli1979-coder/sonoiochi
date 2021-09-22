# 目录

<!-- TOC -->

- [目录](#目录)
- [HRNet描述](#hrnet描述)
    - [概述](#概述)
    - [论文](#论文)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [脚本说明](#脚本说明)
    - [脚本及样例代码](#脚本及样例代码)
    - [脚本参数](#脚本参数)
    - [训练过程](#训练过程)
        - [用法](#用法)
            - [Ascend处理器环境运行](#ascend处理器环境运行)
            - [训练时推理](#训练时推理)
        - [结果](#结果)
    - [评估过程](#评估过程)
        - [用法](#用法-1)
            - [Ascend处理器环境运行](#ascend处理器环境运行-1)
        - [结果](#结果-1)
    - [推理过程](#推理过程)
        - [导出MindIR](#导出mindir)
        - [在Ascend310执行推理](#在ascend310执行推理)
        - [结果](#结果)
- [模型描述](#模型描述)
    - [性能](#性能)
        - [评估性能](#评估性能)
            - [Cityscapes上HRNetV2-W48的性能](#cityscapes上HRNetV2-w48的性能)
- [随机情况说明](#随机情况说明)
- [ModelZoo主页](#modelzoo主页)

<!-- /TOC -->

# HRNet描述

## 概述

HRNet是一个全能型的CV骨干网络，可用于图像分类、语义分割、面部识别等多种CV任务的特征提取阶段。该网络通过在整个处理过程中连接从高到低分辨率的卷积来维持高分辨率表示，并通过重复地融合不同成并行分支的卷积来产生强分辨率表示。

如下为MindSpore使用Cityscapes数据集对HRNetV2-W48进行训练的示例，完成语义分割任务。其中V2表示头部版本，W48表示网络宽度（一号分支特征图的通道数）为48。使用8卡Ascend 910训练需要1000周期，能够达到mIoU值0.7915。

## 论文

1. [High-Resolution Representations for Labeling Pixels and Regions](https://arxiv.org/abs/1904.04514)

# 模型架构

HRNet的总体架构如下:

![HRNet](figures/seg-hrnet.png)

选用V2头部实现语义分割任务，V2头部结构如下：

![head-v2](figures/head-v2.png)

# 数据集

使用数据集：[Cityscapes](https://www.cityscapes-dataset.com/)

Cityscapes数据集包含5000幅高质量像素级别精细注释的街城市道场景图像。图像按2975/500/1525的分割方式分为三组，分别用于训练、验证和测试。数据集中共包含30类实体，其中19类用于验证。

数据集下载后的结构模式如下：

```bash
$SEG_ROOT/data
├─ cityscapes
│  ├─ leftImg8bit
│  │  └─ [original_images]
│  ├─ gtFine
│  │  └─ [label_images]
│  ├─ train.lst
│  └─ val.lst
```

# 环境要求

- 硬件（Ascend）
    - 准备Ascend处理器搭建硬件环境
- 框架
    - [Mindspore](https://www.mindspore.cn/install/en)
- 如需查看详情，请参见如下资源：
    - [MindSpore教程](https://www.mindspore.cn/tutorials/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/docs/api/zh-CN/master/index.html)

# 快速入门

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练和评估：

- Ascend处理器环境运行

```bash
# 分布式训练
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]

# 分布式训练，从指定周期开始恢复训练
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]

# 单机训练
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]

# 单机训练，从指定周期开始恢复训练
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]

# 运行评估
sh scripts/run_eval.sh [DEVICE_ID] [DATASET_PATH] [CHECKPOINT_PATH]
```

如果要在ModelArts上进行模型的训练，可以参考ModelArts的[官方指导文档](https://support.huaweicloud.com/modelarts/)开始进行模型的训练和推理，具体操作如下：

```text
# 训练模型
1. 创建作业
2. 选择数据集存储位置
3. 选择输出存储位置
2. 在模型参数列表位置按如下形式添加参数：
    data_url            [自动填充]
    train_url           [自动填充]
    checkpoint_url      [CHECKPOINT_PATH_OBS]
    modelarts           True
    device_target       Ascend
    run_distribute      [True/False]
    eval_callback       [True/False]
    # 其他可选参数具体详情请参考train.py脚本
3. 选择相应数量的处理器
4. 开始运行

# 评估模型
1. 创建作业
2. 选择数据集存储位置
3. 选择输出存储位置
2. 在模型参数列表位置按如下形式添加参数：
    data_url            [自动填充]
    train_url           [自动填充]
    checkpoint_url      [CHECKPOINT_PATH_OBS]
    modelarts           True
    device_target       Ascend
3. 选择单个处理器
4. 开始运行
```

# 脚本说明

## 脚本及样例代码

```bash
├─ seg-hrnet
│  ├─ ascend310_infer                       # 310推理相关脚本
│  │  ├─ inc
│  │  │  └─ utils.py
│  │  └─ src
│  │  │  ├─ build.sh
│  │  │  ├─ CMakeLists.txt
│  │  │  ├─ main.cc
│  │  │  └─ utils.cc
│  ├─ scripts
│  │  ├─ ascend310_inference.sh             # 启动Ascend310推理（单卡）
│  │  ├─ run_standalone_train.sh            # 启动Ascend单机训练（单卡）
│  │  ├─ run_distribute_train.sh            # 启动Ascend分布式训练（8卡）
│  │  └─ run_eval.sh                        # 启动Asend单机评估（单卡）
│  ├─ data
│  │  ├─ cityscapes
│  │  │  ├─ leftImg8bit
│  │  │  │  └─ [original_images]            # 数据集图像文件
│  │  │  ├─ gtFine
│  │  │  │  └─ [label_images]               # 数据集标签文件
│  │  │  ├─ train.lst                       # 训练集存储路径列表
│  │  │  └─ val.lst                         # 验证集存储路径列表
│  ├─ src
│  │  ├─ model_utils
│  │  │  └─ moxing_adapter.py               # ModelArts设备配置
│  │  ├─ config.py                          # 参数配置
│  │  ├─ basedataset.py                     # 数据集生成器基类
│  │  ├─ cityscapes.py                      # Cityscapes数据集生成器
│  │  ├─ loss.py                            # 损失函数
│  │  ├─ callback.py                        # 训练时推理回调函数
│  │  ├─ seg_hrnet.py                       # HRNet骨干网
│  │  └─ utils.py                           # 参数初始化函数
│  ├─ train_out
│  ├─ export.py                             # 310推理，导出mindir
│  ├─ preprocess.py                         # 310推理，数据预处理
│  ├─ postprocess.py                        # 310推理，计算mIoU
│  ├─ ImageNet-pretrained-hrnet48.ckpt      # 预训练模型
│  ├─ train.py                              # 训练模型
│  └─ eval.py                               # 评估模型
```

## 脚本参数

在配置文件中可以同时配置训练参数和评估参数。

```python
hrnetv2_w48_configuratiom = {
    "data_url": None,                           # 数据集OBS存储路径
    "data_path": None,                          # 数据集本地机器存储路径
    "train_url": None,                          # 训练输出OBS存储路径
    "output_path": None,                        # 训练输出本地机器存储路径
    "checkpoint_url": None,                     # checkpoint文件OBS存储路径
    "checkpoint_path": None,                    # checkpoint文件本地机器存储路径
    "run_distribute": False,                    # 是否为分布式运行
    "device_target": "Ascend",                  # 运行平台
    "workers": 8,
    "modelarts": False,                         # 是否在ModelArts上运行
    "lr": 0.0015,                               # 基础学习率
    "lr_power": 4e-10,                          # 学习率调整因子
    "save_checkpoint_epochs": 20,               # 存储checkpoint的频率
    "keep_checkpoint_max": 20,                  # 保存checkpoint的个数
    "total_epoch": 1000,                        # 总训练周期
    "begin_epoch": 0,                           # 开始周期
    "end_epoch": 1000,                          # 结束周期
    "batchsize": 4,                             # 输入张量批次大小
    "eval_callback": False,                     # 是否使用训练时推理
    "eval_interval": 50,                        # 训练时推理的频率
    "train": {
        "train_list": "/train.lst",             # 训练集文件存储路径列表
        "image_size": [512, 1024],              # 训练输入图像大小
        "base_size": 2048,                      # 训练图像的基础大小
        "multi_scale": True,                    # 是否随机放缩图像
        "flip": True,                           # 是否翻转图像
        "downsample_rate": 1,                   # 下采样率
        "scale_factor": 16,                     # 方法因子
        "shuffle": True,                        # 是否混洗
        "param_initializer": "TruncatedNormal", # 参数初始化方法
        "opt_momentum": 0.9,                    # 动量优化器
        "wd": 0.0005,                           # 权重衰减
        "num_samples": 0                        # 采样数
    },
    "dataset": {
        "name": "Cityscapes",                   # 数据集名称
        "num_classes": 19,                      # 类别数量
        "ignore_label": 255,                    # 不被考虑的类别标签值
        "mean": [0.485, 0.456, 0.406],          # 均值
        "std": [0.229, 0.224, 0.225],           # 方差

    },
    "eval": {
        "eval_list": "/val.lst",                # 验证集文件存储路径列表
        "image_size": [1024, 2048],             # 评估输入图像大小
        "base_size": 2048,                      # 评估图像基础大小
        "batch_size": 1,                        # 评估输入批次大小
        "num_samples": 0,                       # 采样数
        "flip": False,                          # 是否翻转图像
        "multi_scale": False,                   # 是否使用多尺寸特征图
        "scale_list": [1]                       # 放大尺寸列表
    },
    "model": {                                  # 模型相关参数
        "name": "seg_hrnet_w48",                # 模型名称
        "extra": {
            "FINAL_CONV_KERNEL": 1,
            "STAGE1": {                         # stage1参数
                "NUM_MODULES": 1,               # High-resolution module数量
                "NUM_BRANCHES": 1,              # 分支数量
                "BLOCK": "BOTTLENECK",          # 残差块类型
                "NUM_BLOCKS": [4],              # 各分支残差块数量
                "NUM_CHANNELS": [64],           # 各分支特征图通道数
                "FUSE_METHOD": "SUM"            # 分支融合方式
            },
            "STAGE2": {                         # stage2参数
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 2,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [4, 4],
                "NUM_CHANNELS": [48, 96],
                "FUSE_METHOD": "SUM"
            },
            "STAGE3": {                         # stage3参数
                "NUM_MODULES": 4,
                "NUM_BRANCHES": 3,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [4, 4, 4],
                "NUM_CHANNELS": [48, 96, 192],
                "FUSE_METHOD": "SUM"
            },
            "STAGE4": {                         # stage4参数
                "NUM_MODULES": 3,
                "NUM_BRANCHES": 4,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [4, 4, 4, 4],
                "NUM_CHANNELS": [48, 96, 192, 384],
                "FUSE_METHOD": "SUM"
            }
        },
    },
    "loss": {
        "loss_scale": 10,                       # 损失等级
        "use_weights": True,
    },
}
```

## 训练过程

### 用法

#### Ascend处理器环境运行

```bash
# 分布式训练
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK](optional)

# 分布式训练，从指定周期开始恢复训练
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK](optional)

# 单机训练
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK](optional)

# 单机训练，从指定周期开始恢复训练
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK](optional)
```

分布式训练需要提前创建JSON格式的HCCL配置文件。

具体操作，参见[hccn_tools](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools)中的说明。

训练结果保存在示例路径中，文件夹名称以“train”或“train_parallel”开头。您可在此路径下的日志中找到检查点文件以及结果，如下所示。

运行单卡用例时如果想更换运行卡号，可以通过设置环境变量 `export DEVICE_ID=x`。

#### 训练时推理

如果需要训练时推理，在执行shell脚本时为`EVAL_CALLBACK`参数传入`True`即可，其默认值为`False`。

### 结果

使用Cityscapes数据集训练HRNetV2-W48

```text
# 分布式训练结果（8p）
epoch: 1 step: 93, loss is 0.43366703
epoch time: 402070.605 ms, per step time: 4323.340 ms
epoch: 2 step: 93, loss is 0.18313752
epoch time: 24545.020 ms, per step time: 263.925 ms
epoch: 3 step: 93, loss is 0.21468787
epoch time: 24125.228 ms, per step time: 259.411 ms
epoch: 4 step: 93, loss is 0.37483957
epoch time: 23772.640 ms, per step time: 255.620 ms
epoch: 5 step: 93, loss is 0.2204843
epoch time: 23529.092 ms, per step time: 253.001 ms
···
```

## 评估过程

### 用法

#### Ascend处理器环境运行

```bash
# 运行评估
sh scripts/run_eval.sh [DEVICE_ID] [DATASET_PATH] [CHECKPOINT_PATH]
```

### 结果

评估结果保存在示例路径中，文件夹名为“eval”。你可在此路径下的日志文件中找到如下结果：

```text
Total number of images:  500
=========== Validation Result ===========
===> Checkpoint file:  None
===> mIoU: 0.7915385082093452
===> IoU array:
 [0.98450554 0.86698668 0.93139919 0.47847594 0.63927144 0.70170554
 0.74003379 0.82040684 0.92889511 0.62590856 0.95020489 0.84317521
 0.66020216 0.95250602 0.69239851 0.914563   0.82998989 0.67921576
 0.79938756]
=========================================
```

## 推理过程

### 导出MindIR

```bash
python export.py --device_id [DEVICE_ID] --checkpoint_file [CKPT_PATH] --file_name [FILE_NAME] --file_format MINDIR --device_target Ascend
```

### 在Ascend310执行推理

在执行推理之前，必须先通过`export.py`脚本到本mindir文件。以下展示了使用mindir模型执行推理的示例。目前只支持Cityscapes数据集batchsize为1的推理。

```bash
sh scripts/ascend310_inference.sh [MINDIR_PATH] [DATA_PATH] [DEVICE_ID]
```

- `MINDIR_PATH` mindir文件的存储路径
- `DATA_PATH` Cityscapes原始数据集的存储路径
- `DEVICE_ID` 卡号

脚本内部分为三步：

1. `preprocess.py`对原始数据集进行预处理，并将处理后的数据集以二进制的形式存储在`./preprocess_Result/`路径下；
2. `ascend310_infer/src/main.cc`执行推理过程，并将预测结果以二进制的形式存储在`./result_Files/`路径下，推理日志可在`infer.log`中查看；
3. `postprocess.py`利用预测结果与相应标签计算mIoU，计算结果可在`acc.log`中查看。

### 结果

```text
Total number of images:  500
=========== 310 Inference Result ===========
mIoU: 0.7805375699654142
IoU array:
 [0.9822263  0.85431413 0.92618458 0.47425175 0.63154809 0.66750455
 0.71864714 0.79067412 0.92372495 0.61869852 0.94185077 0.82840378
 0.64899521 0.94318618 0.6880863  0.9083234  0.82483778 0.67261768
 0.78613859]
=========================================
```

# 模型描述

## 性能

### 评估性能

#### Cityscapes上HRNetV2-W48的性能

|参数|Ascend 910|
|------------------------------|------------------------------|
|模型版本|HRNetV2-W48|
|资源|Ascend 910；CPU 2.60GHz，192核；内存 755G；系统 Euler2.8|
|上传日期|2021-09-02|
|MindSpore版本|1.1.2|
|数据集|Cityscapes|
|训练参数|epoch=1000, steps per epoch=93, batch_size = 4|
|优化器|SGD|
|损失函数|Softmax交叉熵|
|输出|mIoU|
|损失|0.0507812|
|速度|256毫秒/步（8卡）|
|总时长|6.5小时|

# 随机情况说明

`train.py`中使用了随机种子。

# ModelZoo主页

 请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo)。
