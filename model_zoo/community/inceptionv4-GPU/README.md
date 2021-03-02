# 目录

<!-- TOC -->

- [目录](#目录)
- [Inceptionv4描述](#Inceptionv4描述)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [脚本说明](#脚本说明)
    - [脚本及样例代码](#脚本及样例代码)
    - [脚本参数](#脚本参数)
    - [训练过程](#训练过程)
        - [分布式训练](#分布式训练)
    - [评估过程](#评估过程)
        - [评估](#评估)
- [模型描述](#模型描述)
    - [性能](#性能)
        - [评估性能](#评估性能)
            - [120万张图像上的Inceptionv4](#120万张图像上的Inceptionv4)
        - [推理性能](#推理性能)
            - [120万张图像上的Inceptionv4](#120万张图像上的Inceptionv4)


<!-- /TOC -->

# Inceptionv4描述

Inception-v4是一个卷积神经网络架构，它在Inception家族之前迭代的基础上，简化了架构，比Inception-v3使用了更多的inception模块。这一思想是在2016年发表的"Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning"论文中提出的。

[论文](https://arxiv.org/pdf/1602.07261.pdf)Christian Szegedy, Sergey Ioffe, Vincent Vanhoucke, Alex Alemi. Computer Vision and Pattern Recognition[J]. 2016.

# 模型架构

模型整体结构如论文中所示[link](https://arxiv.org/pdf/1602.07261.pdf)

# 数据集

Imagenet

- 数据集大小：125G，共1000个类、125万张彩色图像
    - 训练集：120G，共120万张图像
    - 测试集：5G，共5万张图像
- 数据格式：RGB
    - 注：数据将在src/dataset.py中处理。

# 环境要求

- 硬件
    - GPU
- 框架
    - Mindspore 1.0

# 快速入门

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练和评估：

- GPU处理器环境运行

  ```python
  # 运行训练示例
  python train.py --dataset_path=$DATA_DIR > train.log 2>&1 &
  bash scripts/run_distribute_train_gpu.sh $DATA_DIR

  # 运行分布式训练示例
  bash scripts/run_distribute_train_gpu.sh $DATA_DIR

  # 运行评估示例
  python eval.py --dataset_path=$DATA_DIR --checkpoint_path > eval.log 2>&1 &
  或
  bash scripts/ run_eval_gpu.sh $DATA_DIR $CKPT_DIR
  ```

# 脚本说明

```bash
    ├── inceptionv4
        ├── README.md                    // googlenet相关说明
        ├── scripts
        │   ├──run_distribute_train_gpu.sh         // 分布式到GPU处理器的shell脚本
        │   ├──run_eval_gpu.sh          // GPU处理器评估的shell脚本
        ├── src
        │   ├──dataset.py             // 创建数据集
        │   ├──inceptionv4et.py          //  googlenet架构
        │   ├──config.py            // 参数配置
        ├── train.py               // 训练脚本
        ├── eval.py               // 评估脚本
```

## 脚本参数

- 在config.py中可以同时配置训练参数和评估参数。

  ```python
    'batch_size': 128,  # 128
    'epoch_size': 250,
    'num_classes': 1000,
    'work_nums': 8,

    'loss_scale': 1024,
    'smooth_factor': 0.1,
    'weight_decay': 0.00004,
    'momentum': 0.9,
    'amp_level': 'O0',
    'decay': 0.9,
    'epsilon': 1.0,

    'keep_checkpoint_max': 10,
    'save_checkpoint_epochs': 10,

    'lr_init': 0.00004,
    'lr_end': 0.000004,
    'lr_max': 0.4,
    'warmup_epochs': 1,
    'start_epoch': 1,
  ```

更多配置细节请参考脚本`config.py`。

## 训练过程

### 分布式训练

- GPU处理器环境运行

  ```bash
  bash scripts/run_distribute_train_gpu.sh $DATA_DIR
  ```

  上述shell脚本将在后台运行分布训练.

## 评估过程

### 评估

- 在GPU处理器环境运行时评估Imagenet数据集

  ```bash
  bash scripts/ run_eval_gpu.sh $DATA_DIR $CKPT_DIR
  ```

  上述python命令将在后台运行，您可以通过eval.log文件查看结果。

# 模型描述

## 性能

### 评估性能

#### 120万张图像上的Inceptionv4

| 参数                 | Ascend                                                      |
| -------------------------- | ----------------------------------------------------------- |
| 模型版本              | Inception V4                                                |
| 资源                   | Tesla V100 *8               |
| MindSpore版本          | 1.0.0                                               |
| 数据集                    | 120万张图像                                                |
| 训练参数        | epoch=250, batch_size=128, lr=0.00004               |
| 优化器                  | RMSProp                                                    |
| 损失函数              | Softmax交叉熵                                       |
| 输出                    | 概率                                                 |
| 速度                      | 8卡：1138毫秒/步                        |
| 总时长                 | 8卡：约4天                                             |

### 推理性能

#### 120万张图像上的Inceptionv4

| 参数          | GPU                      |
| ------------------- | --------------------------- |
| 模型版本       | Inception V1                |
| 资源            | Tesla V100                  |
| MindSpore版本   | 1.0.0                |
| 数据集             | 12万张图像                |
| batch_size          | 128                         |
| 输出             | 概率                 |
| 准确性            | 8卡: top-1: 79.9% top-5: 94.6%               |


