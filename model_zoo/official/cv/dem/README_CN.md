# 目录

<!-- TOC -->

- [目录](#目录)
- [DEM描述](#DEM描述)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [脚本说明](#脚本说明)
    - [脚本及样例代码](#脚本及样例代码)
    - [脚本参数](#脚本参数)
    - [训练过程](#训练过程)
        - [训练](#训练)
    - [评估过程](#评估过程)
        - [评估](#评估)
- [模型描述](#模型描述)
    - [性能](#性能)
        - [评估性能](#评估性能)
- [随机情况说明](#随机情况说明)
- [ModelZoo主页](#modelzoo主页)

<!-- /TOC -->

# DEM描述

深度嵌入模型（Deep Embedding Model, DEM）提出了一种新的零样本学习（Zero-Shot Learning, ZSL)模型，将语义空间映射到视觉特征空间，即将低维空间映射到高维空间，很好地避免了枢纽度（hubness）问题；并提出一种多模态语义特征融合方法，以端到端方式进行联合优化。

[论文](https://arxiv.org/abs/1611.05088) ：Li Zhang, Tao Xiang, Shaogang Gong."Learning a Deep Embedding Model for Zero-Shot Learning" *Proceedings of the CVPR*.2017.

# 模型架构

DEM使用GoogLeNet进行特征提取，然后使用多模态融合方法，分别在特征向量空间、词向量空间和融合空间进行训练。

# 数据集

使用的数据集：AwA, CUB, [下载地址](https://www.robots.ox.ac.uk/~lz/DEM_cvpr2017/data.zip)

```bash
    - 注：数据在dataset.py中加载。
```

- 目录结构如下：

```bash
   └─data
      ├─AwA_data
      │     ├─attribute       #特征向量
      │     ├─wordvector      #词向量
      │     ├─test_googlenet_bn.mat
      │     ├─test_labels.mat
      │     ├─testclasses_id.mat
      │     └─train_googlenet_bn.mat
      └─CUB_data              #结构类似AwA_data
```

# 环境要求

- 硬件(Ascend/GPU/CPU)
    - 使用Ascend、GPU或CPU处理器来搭建硬件环境。
- 框架
    - [MindSpore](https://www.mindspore.cn/install/en)
- 如需查看详情，请参见如下资源：
    - [MindSpore教程](https://www.mindspore.cn/tutorial/training/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/zh-CN/master/index.html)

# 快速入门

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练和评估：

```python
# 将数据集放置在'/data/DEM_data'目录下，重命名并解压
mv data.zip DEM_data.zip
mv ./data.zip /data
cd /data
unzip DEM_data.zip

# 进入脚本目录，训练DEM
sh run_standalone_train_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
示例: sh run_standalone_train_ascend.sh 0 AwA fusion /data/DEM_data ../output

# 进入脚本目录，评估DEM
sh run_standalone_eval_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
示例: sh run_standalone_eval_ascend.sh 0 AwA fusion /data/DEM_data ../output

#注：暂不支持CUB数据集下词向量模式(word)及混合模式(fusion)的训练
```

# 脚本说明

## 脚本及样例代码

```bash
├── cv
    ├── DEM
        ├── README.md                    // DEM描述
        ├── README_CN.md                 // DEM中文描述
        ├── requirements.txt             // 需要的包
        ├── scripts
        │   ├──run_standalone_train_cpu.sh             // CPU训练
        │   ├──run_standalone_train_gpu.sh             // GPU训练
        │   ├──run_standalone_train_ascend.sh          // Ascend训练
        │   ├──run_standalone_eval_cpu.sh             //  CPU评估  
        │   ├──run_standalone_eval_gpu.sh             //  GPU评估
        │   └──run_standalone_eval_ascend.sh          //  Ascend评估
        ├── src
        │   ├──dataset.py           // 数据集加载
        │   ├──demnet.py            // DEM架构
        │   ├──config.py            // 参数配置
        │   ├──kNN.py               // k近邻算法
        │   ├──kNN_cosine.py        // k近邻cosine算法
        │   ├──set_parser.py        // 基本参数
        │   └──utils.py             // 常用函数
        ├── train.py                // 训练脚本
        ├── eval.py                 // 精度验证脚本
        └── export.py               // 推理模型导出脚本
```

## 脚本参数

```python
train.py和config.py中主要参数如下:

--device_target:运行代码的设备, 从"Ascend", "GPU", "CPU"中选择
--device_id:运行代码设备的编号
--dataset:使用的数据集, 从"AwA", "CUB"中选择
--train_mode:训练模式, 从"att"(attribute), "word"(wordvector), "fusion"中选择
--batch_size:训练批次大小
--one_round_step:每次计算精度间的步数
--all_round_step:训练总步数
--data_path:数据集所在路径
--ckpt_path_root:模型保存路径
--file_format:模型转换格式

```

## 训练过程

### 训练

```bash
python train.py --data_path=/YourDataPath --ckpt_path_root=/YourCkptPath --dataset=[AwA|CUB] --train_mode=[att|word|fusion]
# 或进入./script目录, 运行脚本
sh run_standalone_train_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
```

训练结束，损失值如下：

```bash
============== Starting Training ==============
step: 0 / 30000
loss: 0.6622952
total time: 86.05672907829285

step: 200 / 30000
loss: 0.33010426
total time: 97.42542839050293

step: 400 / 30000
loss: 0.313595
total time: 136.96047258377075

...

step: 3000 / 30000
loss: 0.24124229
total time: 296.3245439529419

step: 3200 / 30000
loss: 0.22076494
total time: 309.14029264450073

...
```

模型检查点保存在已指定的目录[CKPT_PATH_ROOT]下。

## 评估过程

### 评估

在运行以下命令之前，请检查用于评估的检查点路径。

```bash
python eval.py --data_path=/YourDataPath --ckpt_path_root=/YourCkptPath --dataset=[AwA|CUB] --train_mode=[att|word|fusion]
# 或进入./script目录, 运行脚本
sh run_standalone_eval_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
```

测试数据集的准确度如下：

```bash
============== Starting Evaluating ==============
accuracy _ AwA _ att = 0.8433656957928802
accuracy _ AwA _ word = 0.7543689320388349
accuracy _ AwA _ fusion = 0.847411003236246
accuracy _ CUB _ att = 0.5884759631776338
```

# 模型描述

## 性能

### 评估性能

| 参数            | DEM_AwA     | DEM_CUB    |
| ------------------ | -------------------|------------------ |
| 资源          | Ascend 910；CPU 2.60GHz，192核；内存 755G；系统 CentOS 8.2             | Ascend 910；CPU 2.60GHz，192核；内存 755G；系统 CentOS 8.2             |
| 上传日期    | 2021-04-26        | 2021-04-26              |
| MindSpore版本    | 1.1.0         | 1.1.0                |
| 数据集      | AwA  | CUB   |
| 训练参数   | steps=30000, batch_size = 64, lr=1e-5 / 1e-4 / 1e-4     |steps=30000, batch_size = 100, lr=1e-5   |
| 优化器     | Adam        | Adam    |
| 损失函数   | MSELoss      | MSELoss   |
| 输出      | 概率         | 概率      |
| 训练模式   | attribute, wordvector, fusion    | attribute   |
| 速度      | 61.4毫秒/步, 44.1毫秒/步, 114.5毫秒/步   |  82.5毫秒/步
| 总时长    | 1949秒 / 1395秒 / 3571秒    |  2582秒
| 微调检查点 | 3040k / 4005k / 7426k (.ckpt文件) | 3660k (.ckpt文件)
| 精度计算方法   | kNN / kNN_cosine / kNN_cosine       | kNN      |

# 随机情况说明

在dataset.py中，我们使用了numpy.random.shuffle()函数进行随机处理。

# ModelZoo主页

请浏览官网[主页](<https://gitee.com/mindspore/mindspore/tree/master/model_zoo>)。  
