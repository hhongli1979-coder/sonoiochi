# 目录

- [TextRCNN 简介](#textrcnn简介)
- [模型结构](#模型结构)
- [数据集](#数据集)
- [环境要求](#环境要求)
- [快速入门](#快速入门)
- [脚本概况](#脚本概况)
    - [脚本与代码样例](#脚本与代码样例)
    - [脚本参数](#脚本参数)
    - [训练过程](#训练过程)
        - [训练](#训练)
    - [推理过程](#推理过程)
        - [推理](#推理)
- [模型概述](#模型概述)
    - [性能](#性能)  
        - [训练性能](#训练性能)
        - [推理性能](#推理性能)
    - [如何使用](#如何使用)
        - [训练](#训练)
- [随机状态概述](#随机状态概述)
- [ModelZoo 主页](#modelzoo主页)

# [TextRCNN 简介](#目录)

TextRCNN是2015年提出的一种用于文本分类的浅层递归卷积神经网络. 模型使用递归神经网络结构来捕捉上下文信息，并利用最大池化层来辨别文本分类中起重要作用的词语。作者在4个常用数据集上进行了实验，结果显示该模型在多数数据集上的表现好于TextCNN和其他浅层网络。

[Paper](http://www.nlpr.ia.ac.cn/cip/~liukang/liukangPageFile/Recurrent%20Convolutional%20Neural%20Networks%20for%20Text%20Classification.pdf):  Siwei Lai, Liheng Xu, Kang Liu, Jun Zhao. "Recurrent Convolutional Neural Networks for Text Classification." *Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence*. 2015.

# [模型结构](#目录)

具体而言，TextRCNN使用了双向递归神经网络来获取每个词语的左侧及右侧的上下文信息，两个隐状态向量和词语的原始词向量拼接作为该词语的表示。其后加入了最大池化层来自动选择重要的词语。原始文献使用了作者自己训练的50维词向量，而我们使用了300维的glove词向量以获得更高的文本分类准确率。

# [数据集](#目录)

您可以使用原始文献中提及的数据集或者其他在相关领域相似模型中广泛使用的数据集来跑脚本代码。在下面的章节中，我们将介绍如何使用相关数据集来跑脚本代码。

使用的数据集: [SST-1](<https://nlp.stanford.edu/sentiment/code.html>)

- 数据集大小：2.86M，11885 条电影评论，按照感情色彩分为5类：极差，差，一般，好，极好
    - 训练集：2.05M，8544 条评论
    - 验证集: 274K, 1101 条评论
    - 测试集：546K，2210 条评论
    - 注意：数据会在 process_data.py 代码中做预处理, 官网下载的原始数据为树形结构

# [环境要求](#目录)

- 硬件（GPU）
    - 准备好具有GPU处理器的硬件环境
- 框架
    - [MindSpore](https://www.mindspore.cn/install)
- 想获得更多信息，请参考下面的链接：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/zh-CN/master/index.html)

# [快速入门](#目录)

通过官网下载安装MindSpore之后，您可以按照如下说明开始训练和评估：

- 在GPU上训练
  要想在GPU上训练，请在配置文件 src/config.py 中将“device_target”设置为“GPU”

  ```python
  # 开启训练示例
  python train.py > train.log 2>&1 &
  OR
  sh scripts/run_train_gpu.sh

  # 运行推理示例
  python eval.py --ckpt_path=[CHECKPOINT_PATH]
  OR
  sh scripts/run_eval_gpu.sh [CHECKPOINT_PATH]
  ```

我们默认使用SST-1情感分类数据集。

# [脚本概况](#目录)

## [脚本与代码样例](#目录)

```bash
├── model_zoo
    ├── README.md                          // 对所有模型的介绍
    ├── textrcnn
        ├── README_cn.md                    // 对textrcnn模型的中文介绍
        ├── README_en.md                    // 对textrcnn模型的英文介绍
        ├── scripts
        │   ├──run_train_gpu.sh         // 在GPU上训练的shell脚本
        │   ├──run_eval_gpu.sh          // 在GPU上评估的shell脚本
        │   ├──run_download_process_data.sh          // 下载并预处理 SST-1 数据集和 glove.42B.300d 词向量
        ├── src
        │   ├──dataset.py             // 创建数据集
        │   ├──textrcnn.py          // textrcnn模型结构
        │   ├──pooling.py          // 加入了 MaxPool1d 算子
        │   ├──config.py            // 参数配置
        ├── process_data.py     // 将 SST-1 数据集从树形结构转换为文本-标签集结构 在GLOVE词向量文件第一行写入 "1917494 300\n" 表示词表大小和词向量维度
        ├── train.py               // 训练脚本
        ├── eval.py               //  评估脚本

```

## [脚本参数](#目录)

训练和评估的参数可以在config.py中设置

- TextRCNN模型, SST-1 数据集配置

  ```python
  'nump_classes': 5        # 数据集中的类别数
  'lr_normal': 1.2e-3            # 正常态学习率
  'batch_size': 64         # 训练批次大小
  'epoch_size': 3         # 训练轮数
  'weight_decay': 0      # 权重衰减
  'warmup_range': 0 / 20    # 学习率热身态占比（学习率线性增加）
  'normalrun_range': 13 / 20    # 学习率正常态占比 (学习率保持不变)
  'shrink1_range': 0 / 20    # 学习率第一次收缩态占比 (学习率较正常态阶梯下降)
  'shrink2_range': 7 / 20    # 学习率第二次收缩态占比 (学习率较第一次收缩态阶梯下降)
  'seq_length': 55    # 输入文本长度
  'wordvec_length': 300       # GLOVE词向量维度
  'rnn_hidden_size': 300        # 递归神经网络隐状态维度
  'text_hidden_size': 400    # 递归神经网络之后的稠密层维度
  'drop_out': 0.5    # 递归神经网络的丢弃率（保留率）
  'num_layers': 1    # 递归神经网络层数
  'data_path': './data/SST/'  # 训练和评估数据集路径
  'glove_path':'./data/glove.42B/glove.42B.300d.txt'    # GLOVE词向量路径
  'device_target': 'GPU' # 跑模型使用的设备
  'keep_checkpoint_max': 4 # 最多只保留这些数目的检查点
  ```

想了解更多的配置细节，请参考“config.py”脚本

## [训练过程](#目录)

### 训练

- GPU上训练

  执行一次

  ```bash
  python train.py > train.log 2>&1 &
  ```

  或者

  ```bash
  sh scripts/run_train_gpu.sh
  ```

  这一python命令会在后台运行，您可以在train.log中查看结果。

  训练结束后，您会在默认的“./models”文件夹里看到多个检查点文件。

## [评估过程](#目录)

### 评估

- 在GPU上使用SST-1数据集进行评估

  运行下面的命令前，请检查用于评估的检查点文件路径。

  ```bash
  python eval.py --ckpt_path=[CHECKPOINT_PATH]  > eval.log 2>&1 &
  ```

  或者

  ```bash
  sh scripts/run_eval_gpu.sh [CHECKPOINT_PATH]
  ```

  上面的命令会在后台运行。您可以在“eval.log”中查看结果。
  --ckpt_path可以是包含检查点文件的文件夹路径或者检查点文件。当它代表文件夹时，脚本会自动寻找文件夹中的最后一个检查点评估（检查点按照名称字母序升序排列）。不输入ckpt_path参数时默认为"./models"文件夹。
  测试集的精度可以按如下方式获取：

  ```python
  # grep "accuracy: " eval.log
  [INFO] accuracy:  0.49494485294117646
  ```

# [模型概述](#目录)

## [性能](#目录)

### 性能评估

#### TextRCNN 在 SST-1数据集上

| 参数                 | GPU                    |
| -------------------------- | ---------------------- |
| 资源                   | NV SMX2 V100-32G       |
| MindSpore 版本          | 1.0.0                  |
| 数据集                   | SST-1               |
| 训练参数        | epoch=3, batch_size=64, lr_normal=1.2e-3, weight_decay=0    |
| 优化器                  | Adam               |
| 损失函数              | Softmax Cross Entropy  |
| 输出                    | probability            |
| 损失                       | <1.0                |
| 速率                      | 单卡：20.4ms/step      |
| 总时间                 | 单卡：17s      |
| 检查点 | 82.20M (.ckpt file)    |

### 推理性能

#### TextRCNN 在 SST-1数据集上

| 参数          | GPU                         |
| ------------------- | --------------------------- |
| 资源            | GPU                         |
| MindSpore 版本   | 1.0.0                       |
| 数据集             | SST-1 11,855 条电影评论     |
| 批次大小         | 64                         |
| 输出             | probability                 |
| 准确率            | 单卡：49.49%     |

## [如何使用](#目录)

### 推理

如果您需要使用训练好的模型在多个硬件平台上执行推理，例如 GPU，Ascend 910 或 Ascend 310，您可以参考这个[链接](https://www.mindspore.cn/tutorial/training/en/master/advanced_use/migrate_3rd_scripts.html). 按照如下步骤执行，这是一个简单的例子:

- GPU上运行:

  ```python
  # 设置环境
  context.set_context(mode=context.GRAPH_HOME, device_target="GPU")

  # 加载数据集以供推理
  dataset = mindspore.dataset.GeneratorDataset(source, column_names=["data", "label"], shuffle=True)

  # 定义模型
  net = TestRCNN(model_config)
  opt = nn.Adam(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate=learning_rate,
                 weight_decay=train_config.weight_decay)
  loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
  model = Model(net, loss_fn=loss, optimizer=opt, metrics={'acc': Accuracy()})


  # 在数据集上做预测
  acc = model.eval(dataset)
  print("accuracy: ", acc)

  ```

# [随机状态概述](#目录)

在train.py中，我们将种子设置为1（set_seed(1)），这样每次跑代码都会得到相同的初始状态和相同的结果。如果您想要更随机的结果可以去掉这行代码。

# [ModelZoo 主页](#目录)

 请参考官方 [主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).  
