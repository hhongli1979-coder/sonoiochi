# 目录

[View English](./README.md)

<!-- TOC -->

- [目录](#目录)
- [FastText介绍](#FastText介绍)
- [网络模型结构](#网络模型结构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速启动](#快速启动)
- [代码目录结构说明](#代码目录结构说明)
- [数据集准备](#数据集准备)
- [配置文件](#配置文件)
- [训练过程](#训练过程)
- [推理过程](#推理过程)
- [训练性能](#训练性能)
- [推理性能](#推理性能)
- [随机情况描述](#随机情况描述)

<!-- /TOC -->

# FastText介绍

FastText是一种简单高效的快速文本分类算法。它由Armand Joulin, Tomas Mikolov等人在2016年的“Bag of Tricks for Efficient Text Classification”一文中提出。它类似于CBOW模型架构中中间的单词被一个标签替换。FastText采用ngram特性作为附加特性来获取单词的信息。它在保持较高的精度的同时加快了训练和测试的速度，广泛应用于各种文本分类任务中。

# 网络模型结构

FastText模型主要由输入层、隐藏层和输出层组成，其中的输入是单词序列(文本或句子)。输出层是单词序列属于不同类别的概率。隐层由多个词向量的平均值构成。通过线性变换将特征映射到隐含层，再从隐含层映射到标签。

# 数据集

可以基于原始论文中提到的数据集运行脚本，也可以在相关领域中广泛使用。在下面几节中，我们主要考虑了下面三种数据集：
AG's news topic classification dataset
DBPedia Ontology Classification Dataset
Yelp Review Polarity Dataset

# 环境要求

框架：MindSpore

# 快速启动

准备好数据集后，可以通过以下方式进行训练和推理：

```bash
#单卡训练：
cd ./scripts
sh run_standalone_train.sh [TRAIN_DATASET] [DEVICEID]
#多卡训练：
sh run_distribute_train.sh [TRAIN_DATASET] [RANK_TABLE_PATH]
#推理：
sh run_eval.sh [EVAL_DATASET_PATH] [DATASET_NAME] [MODEL_CKPT] [DEVICEID]
```

# 代码目录结构说明

```text
├── fasttext
  ├── README.md                              // FastText模型介绍
  ├── src
  │   ├──config.py                           // 项目相关参数
  │   ├──create_dataset.py                   // 准备数据集
  │   ├──fasttext_model.py                   // FastText模型信息
  │   ├──fasttext_train.py                   // 使用FastText模型架构
  │   ├──load_dataset.py                     // 加载提供给模型的数据集
  │   ├──lr_scheduler.py                     // 调整学习率
  ├── scripts
  │   ├──run_distributed_train.sh            // 分布式训练的shell脚本
  │   ├──run_eval.sh                         // 独立推理的shell脚本
  │   ├──run_standalone_train.sh             // 独立训练的shell脚本
  ├── eval.py                                // 推理文件.
  ├── train.py                               // 训练文件
```

# 数据集准备

分别下载三个数据集并解压

```bash
运行下面的脚本进行数据处理，将原始数据转换为mindrecord格式进行训练和推理
cd scripts
sh creat_dataset.sh [SOURCE_DATASET_PATH] [DATASET_NAME]
```
 
# 配置文件

训练和推理的参数在config.py文件中设置，所有的数据集使用相同的参数名称，参数值可以根据需要来修改。

相关网络参数有：
```text
   vocab_size                   #词汇量
   buckets                      #桶序列长度.
   test_buckets                 #测试数据集桶序列长度
   batch_size                   #输入数据集的批处理大小
   embedding_dims               #每个嵌入向量的大小
   num_class                    #标签的个数
   epoch                        #总的训练部署.
   lr                           #初始学习率
   min_lr                       #最小学习率
   poly_lr_scheduler_power      #用于计算学习率的一个值
   pretrain_ckpt_dir            #预训练checkpoint方向
   keep_ckpt_max                #最大的ckpt文件数
```

# 训练过程

1P训练用法：

```bash
  train.py [--data_path DATASET] [--data_name DATANAME][--is_distributed 0]
```

选项：

```text
  data_path		        #输入数据的文件路径
  data_name		        #数据集的名称，默认为dbpedia”，可选项为dbpedia、ag、yelp_p
  is_distributed        #是否进行多卡训练，默认为0表示进行单卡训练
```
或

```bash
运行/scripts/run_standalone_train.sh [DATASET_PATH] [DEVICEID]
```

多GPU环境下8P训练用法

```bash
mpirun -n 8 python train.py [--data_path DATASET] [--data_name DATANAME] [--is_distributed 1]
```
选项：

```text
  data_path		               #输入数据的文件路径
  data_name		               #数据集的名称，默认为dbpedia”，可选项为dbpedia、ag、yelp_p
  is_distributed               #是否进行多卡训练，默认为0表示进行单卡训练
```
或

```bash
运行/scripts/run_distributed_train.sh 
```

# 推理过程

eval.py启动

```bash
eval.py [--data_path DATASET][ --data_name DATANAME]
           [--model_ckpt MODEL_CKPT]
```

选项：

```text
  data_path          #用于推理的数据集的路径
  data_name          #用于推理的数据集的名称
  model_ckpt         #checkpoint 文件地址
```

run_eval.sh启动

```bash
运行/scripts/run_eval.sh [DATASET_PATH] [DATASET_NAME] [MODEL_CKPT] [DEVICEID]
```

# 训练性能

| 参数                       | 值|
| -------------------------- | -------------------------------------------------------------- |
| MindSpore版本              | 1.0.1                                                     |
| 数据集             | AG's News Topic Classification Dataset                                    |
| 训练参数          | epoch=5, batch_size=512                                                          |
| 优化器	                    | Adam                                |
| 损失函数	        | Softmax Cross Entropy                                        |
| 输出	                  | 概率值                                                           |
| Loss                       | 0.0085                                                          |
| Params (M)                 | 22                                                            |

| 参数                       | 值|
| -------------------------- | -------------------------------------------------------------- |
| MindSpore版本              | 1.0.1                                                     |
| 数据集             | DBPedia Ontology Classification Dataset                                    |
| 训练参数          | epoch=5, batch_size=4096                                                          |
| 优化器                    | Adam                                |
| 损失函数	        | Softmax Cross Entropy                                        |
| 输出	                  | 概率值                                                           |
| Loss                       | 0.0022                                                          |
| Params (M)                 | 106                                                            |

| 参数                       | 值|
| -------------------------- | -------------------------------------------------------------- |
| MindSpore版本              | 1.0.1                                                     |
| 数据集             | DBPedia Ontology Classification Dataset                                    |
| 训练参数          | epoch=5, batch_size=2048                                                          |
| 优化器                    | Adam                                |
| 损失函数	        | Softmax Cross Entropy                                        |
| 输出	                  | 概率值                                                           |
| Loss                       | 0.0012                                                          |
| Params (M)                 | 103                                                            |

# 推理性能
| 参数                       | 值|
| -------------------------- | -------------------------------------------------------------- |
| MindSpore版本              | 1.0.1                                                     |
| 数据集             | AG's News Topic Classification Dataset                                    |
| batch_size                    | 512|
| 输出	                  | 标签索引                                                           |
| 准确率                       | 0.9248                                                          |

| 参数                       | 值|
| -------------------------- | -------------------------------------------------------------- |
| MindSpore版本              | 1.0.1                                                     |
| 数据集             | DBPedia Ontology Classification Dataset                                   |
| batch_size                    | 4096|
| 输出	                  | 标签索引                                                           |
| 准确率                       | 0.9861                                                          |

| 参数                       | 值|
| -------------------------- | -------------------------------------------------------------- |
| MindSpore版本              | 1.0.1                                                     |
| 数据集             | DBPedia Ontology Classification Dataset                                   |
| batch_size                    | 2048|
| 输出	                  | 标签索引                                                           |
| 准确率                       | 0.9589                                                          |

# 随机情况描述

只有一种随机情况：一些模型权重的初始化

在train.py中设置一些种子来避免权重初始化的随机性
