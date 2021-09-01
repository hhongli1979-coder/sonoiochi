# High-resolution networks (HRNets) for Semantic Segmentation

## 目录

* [目录](#目录)
* [介绍](#介绍)
* [分割模型](#分割模型)
  * [模型](#模型)
* [快速开始](#快速开始)
  * [安装](#安装)
  * [数据准备](#数据准备)
  * [训练和验证](#训练和验证)
* [参考文献](#参考文献)

## 介绍

本代码是基于MindSpore框架实现的 [high-resolution representations for Semantic Segmentation](https://arxiv.org/abs/1904.04514) 。

通过在HRNet中添加一个如下图所示的简单的分割头部，综合四个不同分辨率的特征图，通过一层1x1的卷积融合这些特征图，然后再将输出传递进分类器进行分类。训练和验证使用的数据集是Cityscapes。

![HRNet-v2-seg](figures/seg-hrnet.png)

## 分割模型

使用ImageNet的预训练模型初始化模型参数。可通过该链接获取预训练模型：[j5rg](https://pan.baidu.com/s/1goeT9vH54if2SVGgXxjORQ)。

上述预训练模型并非是通过使用ImageNet训练基于MindSpore框架实现的用于图像分类的HRNet或得到的，而是由 [官方提供的PyTorch预训练模型](https://github.com/HRNet/HRNet-Image-Classification) 转换而来的。转化脚本可参考博客： [Convert PyTorch checkpoint file to MindSpore](https://blog.csdn.net/weixin_41008021/article/details/119350204) 。

### 模型

在Cityscapes数据集上的表现。模型训练和验证的输入尺寸为512x1024和1024x2048。

超参数设置如”训练和验证“章节所示，得到的模型性能如下所示。

|    model    | Train Set | Test Set | #Params | GFLOPs | Multi-scale | Flip | mIoU  | Link |
| :---------: | :-------: | :------: | :-----: | :----: | :---------: | :--: | :---: | ---- |
| HRNetV2-W48 |   Train   |   Val    |  65.8M  | 696.2  |     No      |  No  | 79.15 |      |

## 快速开始

### 安装

1. 安装 MindSpore=r1.2
2. git clone
3. 安装依赖包：pip install -r requirements.txt

工程中文件的布局应如下所示：

```bash
├─ seg-hrnet
│  ├─ data
│  │  ├─ cityscapes
│  │  │  ├─ leftImg8bit
│  │  │  │  └─ [original_images]
│  │  │  ├─ gtFine
│  │  │  │  └─ [label_images]
│  │  │  ├─ train.lst
│  │  │  └─ val.lst
│  ├─ src
│  │  ├─ model_utils
│  │  │  └─ moxing_adapter.py
│  │  ├─ config.py
│  │  ├─ basedataset.py
│  │  ├─ cityscapes.py
│  │  ├─ loss.py
│  │  ├─ callback.py
│  │  ├─ seg_hrnet.py
│  │  └─ utils.py
│  ├─ train_out
│  ├─ loss_log_files
│  ├─ ImageNet-pretrained-hrnet48.ckpt
│  ├─ train.py
│  └─ eval.py
```

### 数据准备

需要下载数据集 [Cityscapes](https://www.cityscapes-dataset.com/)。

数据集的存储目录布局应如下所示：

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

### 训练和验证

支持在本地机器、ModelArts上单卡、多卡训练和在单卡验证；

支持训练时验证，将参数`eval_callback`设为`True`，并设置验证频率`eval_interval`，意为每训练N个周期执行一次验证。验证结束会保存当前最佳checkpoint。

1. **在本地机器训练和验证**

1. 训练

   使用单卡训练：

   ```bash
   sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]
   ```

   或

   ```bash
   sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]
   ```

   使用多卡训练：

   ```bash
   sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]
   ```

   或

   ```bash
   sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]
   ```

2. 验证

   ```bash
   sh scripts/run_eval.sh [DEVICE_ID] [DATASET_PATH] [CHECKPOINT_PATH]
   ```

#### 2. 在ModelArts训练和验证

1. 训练

   多卡训练

   | 参数名称               | 参数类型 | 传入值                                            |
   | ---------------------- | -------- | ------------------------------------------------- |
   | train_url              | str      | [Storage path of checkpoints.]                    |
   | data_url               | str      | [Storage path of dataset.]                        |
   | modelarts              | str      | True                                              |
   | device_target          | str      | Ascend                                            |
   | run_distribute         | str      | True                                              |
   | checkpoint_url             | str      | [Storage path of ImageNet pretrained checkpoint.] |
   | begin_epoch            | int      | 0                                                 |
   | end_epoch              | int      | 1000                                              |
   | batchsize              | int      | 4                                                 |
   | eval_callback          | str      | True                                              |
   | eval_interval          | int      | 20                                                |

   如果需要单卡训练，仅需要将`run_distribute`设为`False`，并选择单卡。

2. 验证

   使用单卡进行验证。

   | 参数名称      | 参数类型 | 传入值                                               |
   | ------------- | -------- | ---------------------------------------------------- |
   | train_url     | str      | [An useless argument.]                               |
   | data_url      | str      | [Storage path of dataset.]                           |
   | device_target | str      | Ascend                                               |
   | modelarts     | str      | True                                                 |
   | checkpoint_url      | str      | [Storage path of checkpoint, ending with ".*ckpt*".] |

## 参考文献

[1] Deep High-Resolution Representation Learning for Visual Recognition. Jingdong Wang, Ke Sun, Tianheng Cheng, Borui Jiang, Chaorui Deng, Yang Zhao, Dong Liu, Yadong Mu, Mingkui Tan, Xinggang Wang, Wenyu Liu, Bin Xiao. Accepted by TPAMI. [download](https://arxiv.org/pdf/1908.07919.pdf)