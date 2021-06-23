# 目录

<!-- TOC -->

- [目录](#目录)
- [Deep and Cross](#Deep and Cross)
    - [介绍](##介绍)
    - [环境](##环境)
    - [依赖](##依赖)
    - [项目文件](##项目文件)
    - [数据集](##数据集)
    - [快速开始](##快速开始)
        - [数据集预处理](###数据集预处理)
        - [训练](###训练)
            - [GPU处理器环境运行](####GPU处理器环境运行)
    - [评估过程](##评估过程)
        - [评估](###评估)
    - [性能](##性能)
        - [训练性能](###训练性能)
        - [评估性能](###评估性能)

<!-- /TOC -->



# Deep and Cross

## 介绍

Deep & Cross Network(DCN)是来自于 2017 年 google 和 Stanford 共同完成的一篇工作，用于广告场景下的点击率预估（CTR），对比同样来自 google 的工作 Wide & Deep，DCN 不需要特征工程来获得高阶的交叉特征，对比 FM 系列的模型，DCN 拥有更高的计算效率并且能够提取到更高阶的交叉特征。模型结构如下图：
![输入图片说明](https://images.gitee.com/uploads/images/2021/0115/110433_46ccb12c_1775934.png "屏幕截图.png")

## 环境
* Ubuntu 18.04 Server
* python 3.7.5

## 依赖

*  mindspore==1.2.0

## 项目文件

  > ```bash
  > .
  > └─data
  >   ├─origin_data                # 原始数据集
  >   ├─mindrecord                 # 生成的mindrecord数据集文件夹
  > └─src                
  >   ├─preprocess_data.py         # 数据预处理,生成mindrecord数据文件
  >   ├─deep_and_cross.py          # 定义模型
  >   ├─metrics.py                 # 定义AUC
  >   ├─datasets.py                # 载入数据集     
  >   ├─config.py                  # 初始化参数设置
  >   ├─callbacks.py               # 定义loss callback等
  > └─scripts
  >   ├─run_train_multi_gpu.sh     # 多卡训练脚本
  >   ├─run_train_gpu.sh           # 单卡训练脚本
  >   ├─run_eval.sh                # 验证脚本
  > ├─train.py                     # 模型训练
  > ├─eval.py                      # 模型验证
  > ├─README.md                    # readme文件
  > ```


## 数据集
所用数据集：criteo数据集 地址： http://labs.criteo.com/2014/02/download-dataset/
  > ```bash
  > mkdir -p data/origin_data && cd data/origin_data
  > wget DATA_LINK   #下载数据集到当前文件夹
  > tar -zxvf dac.tar.gz
  > ``
解压完成后数据集文件组织方式如下：
  
  > ```bash
  > .
  > └─data
  >   ├─origin_data                # 数据集
  >     └ train.txt                
  >     ├─test.txt
  >     ├─readme.txt
  > ```
preprocess_data.py中数据集相关参数如下：
```bash
    parser.add_argument("--data_path", type=str, default="./data/", help='The path of the data file') 
    parser.add_argument("--dense_dim", type=int, default=13, help='The number of your continues fields')
    parser.add_argument("--slot_dim", type=int, default=26,
                        help='The number of your sparse fields, it can also be called catelogy features.')
    parser.add_argument("--threshold", type=int, default=100,
                        help='Word frequency below this will be regarded as OOV. It aims to reduce the vocab size')
    parser.add_argument("--train_line_count", type=int, help='The number of examples in your dataset')
    parser.add_argument("--skip_id_convert", type=int, default=0, choices=[0, 1],
                        help='Skip the id convert, regarding the original id as the final id.')

```


## 快速开始

### 数据预处理
把训练集和验证集数据生成对应的mindsrecord文件。
下载、解压好数据集后，在dcn主目录下运行下述脚本，生成结果放在data/mindrecord 下
```bash
python src/preprocess_data.py --data_path=./data/ --dense_dim=13 --slot_dim=26 --train_line_count=45840617
```
### 训练

#### GPU处理器环境运行

- 单设备训练（1p）

```bash
python train.py  --device_target="GPU" --is_distributed=0 --device_id=0  > output.train.log 2>&1 &
或
sh scripts/run_train_gpu.sh
```
- 分布式训练

```bash
- 分布式训练（8p）
mpirun -n 8 python train.py --device_target="GPU" --is_distributed=1 > output.distributed.train.log 2>&1 &
或
sh scripts/run_train_multi_gpu.sh
```

训练的参数可以在config.py中修改。

config.py中训练相关参数如下：
```bash
    parser = argparse.ArgumentParser(description='DeepCross')
    parser.add_argument("--device_target", type=str, default="GPU", choices=["Ascend", "GPU"],
                        help="device where the code will be implemented. (Default: GPU)")
    parser.add_argument("--device_id", type=int, default=0, help="device id")
    parser.add_argument("--data_path", type=str, default="./data/mindrecord",
                        help="This should be set to the same directory given to the data_download's data_dir argument")
    parser.add_argument("--epochs", type=int, default=5, help="Total train epochs")
    parser.add_argument("--full_batch", type=int, default=0, help="Enable loading the full batch ")
    parser.add_argument("--batch_size", type=int, default=16000, help="Training batch size.")
    parser.add_argument("--eval_batch_size", type=int, default=16000, help="Eval batch size.")
    parser.add_argument("--field_size", type=int, default=39, help="The number of features.")
    parser.add_argument("--vocab_size", type=int, default=200000, help="The total features of dataset.")
    parser.add_argument("--emb_dim", type=int, default=30, help="The dense embedding dimension of sparse feature.")
    parser.add_argument("--deep_layer_dim", type=int, nargs='+', default=[1024, 1024],
                        help="The dimension of all deep layers.")
    parser.add_argument("--cross_layer_num", type=int, default=6, help="Cross layer num")
    parser.add_argument("--deep_layer_act", type=str, default='relu',
                        help="The activation function of all deep layers.")
    parser.add_argument("--keep_prob", type=float, default=1.0, help="The keep rate in dropout layer.")
    parser.add_argument("--dropout_flag", type=int, default=0, help="Enable dropout")
    parser.add_argument("--output_path", type=str, default="./output/")
    parser.add_argument("--ckpt_path", type=str, default="./checkpoints/", help="The location of the checkpoint file.")
    parser.add_argument("--eval_file_name", type=str, default="eval.log", help="Eval output file.")
    parser.add_argument("--loss_file_name", type=str, default="loss.log", help="Loss output file.")
    parser.add_argument("--host_device_mix", type=int, default=0, help="Enable host device mode or not")
    parser.add_argument("--dataset_type", type=str, default="mindrecord", help="tfrecord/mindrecord/hd5")
    parser.add_argument("--parameter_server", type=int, default=0, help="Open parameter server of not")
    parser.add_argument("--is_distributed", type=int, default=0, help="0/1")

```
## 评估过程

### 评估

```bash
python eval.py  --ckpt_path=YOUR_CHECKPOINT_PATH(按默认参数训练可设置为./checkpoints/deepcross_train-10_2582.ckpt)
或
sh scripts/run_eval.sh YOUR_CHECKPOINT_PATH
```

## 性能

### 训练性能
按照config.py的默认参数进行训练
| 参数           | single GPU                                  | 8 GPUs                                      |
| -------------------------- | ---------------------------------------------- |------------------------------------|
| 模型版本                | Deep and Cross                                          |Deep and Cross                                           |
| 资源                   | Tesla V100-32G    |Tesla V100-32G x 8                                 |
| MindSpore版本        | 1.2.0                                  |1.2.0                                             |
| 数据集                | Criteo                                        |Criteo                                     |
| 训练参数  | epoch=10, steps=2582 per epoch, batch_size = 16000, lr=1e-4   |epoch=10, steps=2582 per epoch, batch_size = 16000, lr=1e-4  |
| 优化器                  | Adam                                                       | Adam                 |
| 损失函数 | SigmoidCrossEntropyWithLogits| SigmoidCrossEntropyWithLogits|
| 模式              |  GRAPH_MODE                                               |      GRAPH_MODE                  |
| 损失             | 0.43889                                          |0.43768                                       |
| 速度 | 109 毫秒/step，280 秒/epoch | 109毫秒/step，283秒/epoch |
| 调优检查点 | 95M（.ckpt 文件）                                           |    95M （.ckpt 文件）               |

### 评估性能
按照config.py 中的默认参数进行评估 
| 参数  | (single GPU)               | (8 GPUs)|
| ------------------- | --------------------------- |---------------------|
| 模型版本      | Deep and Cross                       |    Deep and Cross                       |
| 资源        | Tesla V100-32G                  |   Tesla V100-32G x 8                         |
| MindSpore版本   | 1.2.0                 |1.2.0                     |
| 数据集 | Criteo | Criteo |
| batch_size          |   16000                        |    16000                          |
| 输出 | AUC | AUC |
| 准确率 | AUC=0.8039889715016018 |AUC=0.8036051894288839 |
