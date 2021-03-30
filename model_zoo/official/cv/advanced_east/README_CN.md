# AdvancedEAST

## 介绍

AdvancedEAST 由EAST [EAST:An Efficient and Accurate Scene Text Detector](https://arxiv.org/abs/1704.03155v2) 改进得到。
网络结构如下图所示![AdvancedEast network arch](AdvancedEast.network.png)。
本项目由 [huoyijie/AdvancedEAST](https://github.com/huoyijie/AdvancedEAST)(数据处理, 网络结构, 预测) 和 [BaoWentz/AdvancedEAST-PyTorch](https://github.com/BaoWentz/AdvancedEAST-PyTorch)(计算准确率、召回率、Fscore)继承而来。
模型主要分为特征提取部分、特征合成部分以及最后的输出部分。特征提取使用的是VGG16网络骨干部分，主要为卷积层；特征合成部分主要使用了上采样层，上采样方法为最近邻采样。本网络没有未开发算子。

## 环境

* Ubuntu 18.04 Server
* python 3.7.5

## 依赖

* mindspore==1.1.1
* shapely==1.7.1
* numpy==1.19.4
* tqdm==4.36.1
* opencv==4.4.0.46

## 项目文件

```bash
├── vgg16
    ├── README.md                             // 项目介绍
    ├── scripts
    │   ├── run_standalone_train_gpu.sh       // 单GPU训练shell脚本
    │   ├── run_distribute_train_gpu.sh       // 多GPU训练shell脚本
    │   ├── run_eval.sh                       // 推理脚本
    ├── src
    │   ├── advanced_east.py                  // 具体执行训练
    │   ├── config.py                         // 参数配置
    │   ├── dataset.py                        // 数据集相关操作
    │   ├── label.py                          // 转换label
    │   ├── logging.py                        // 记录日志信息
    │   ├── losses.py                         // 定义loss
    │   ├── model.py                          // 定义网络
    │   ├── nms.py                            // 计算nms
    │   ├── predict.py                        // 为图片计算预测的文字框
    │   ├── preprocess.py                     // 预处理数据
    │   ├── score.py                          // 计算准确率、召回率、F score
    ├── data_preprocess.py                    // 输出预处理，生成Mindrecord
    ├── train.py                              // 训练脚本
    ├── eval.py                               // 评估脚本
```

## 数据集

ICPR MTWI 2018 挑战赛二：网络图像的文本检测，[链接](https://tianchi.aliyun.com/competition/entrance/231651/introduction)。原链接已经无法下载数据集，数据集由原项目作者提供，[百度云链接](https://pan.baidu.com/s/1NSyc-cHKV3IwDo6qojIrKA)，  密码: ye9y。共10000张图片和对应的label信息
，分成9000张和1000张两个文件夹。训练集和验证集由9000张图片部分以9比1的比例随机划分生成。如果是自己的数据集，更改config.py中数据集相关参数即可，数据集文件组织方式如下：

  > ```bash
  > .
  > └─data_dir
  >   ├─images                # 数据集
  >   └─txt                   # 数据集文字框的坐标
  > ```

config.py中数据集相关参数如下：

```bash
    'validation_split_ratio': 0.1,      # 验证集占比
    'total_img': 9000,                  # 数据集大小
    'data_dir': './icpr/',              # 数据集所在文件夹
    'train_fname': 'train.txt',         # 训练集图片文件名
    'val_fname': 'val.txt',             # 验证集图片文件名
    'mindsrecord_train_file': 'advanced-east.mindrecord',               # 训练集对应mindsrecord文件名
    'mindsrecord_test_file': 'advanced-east-val.mindrecord',            # 验证集对应mindsrecord文件名
    'origin_image_dir_name': 'images_9000/',    # 数据集原始图片文件夹
    'train_image_dir_name': 'images_train/',    # 预处理后数据集图片文件夹
    'origin_txt_dir_name': 'txt_9000/',         # 数据集坐标文本文件夹
    'train_label_dir_name': 'labels_train/',    # 预处理后带坐标信息的数据文件夹
```

## 快速入门

通过官方网站安装MindSpore后，在配置完数据config之后，您可以按照如下步骤进行训练和评估：

GPU处理器环境运行

```bash
训练示例
python train.py --device_target="GPU" --device_id=[DEVICE_ID]  > output.train.log 2>&1 &

分布式训练示例
sh run_distribute_train_gpu.sh

评估示例
python eval.py --device_target="GPU" --device_id=[DEVICE_ID] --ckpt ckpt_filename
               --method  DATASET_TYPE --path img_filename > output.eval.log 2>&1 &
```

## 运行项目

### 数据预处理

将所有图片进行缩放，缩放到指定大小，将所有的标签信息（文本框顶点信息）制作成用于训练的格式，把训练集和验证集数据生成对应的mindrecord文件。
下载并解压数据以及配置好config之后，运行data_preprocess.py以生成mindrecord文件。

### 训练

#### GPU处理器环境运行

单设备训练（1p）

```bash
用法：train.py [--device_target TARGET][--is_distributed VALUE]
                [--device_id DEVICE_ID][--pre_trained PRE_TRAINED]
                [--ckpt_path CHECKPOINT_PATH][--ckpt_interval INTERVAL_STEP]

选项：
  --device_target       训练后端类型，Ascend或GPU，默认为Ascend。
  --is_distributed      训练方式，是否为分布式训练，值可以是0或1。
  --device_id           用于训练模型的设备。
  --pre_trained         是否有已经训练的模型，载入它继续训练。
  --ckpt_path           存放output的路径。
  --ckpt_interval       保存检查点的轮次间隔。
```

分布式训练

```bash
# 分布式训练（8p）
bash scripts/run_distribute_train_gpu.sh
```

训练的参数可以在config.py中修改。

config.py中训练相关参数如下：

```bash
    'initial_epoch': 0,     # 训练开始时的epoch
    'epoch_num': 24,        # epoch数
    'learning_rate': 1e-3,  # 初始化学习率
    'decay': 5e-4,          # weightdecay参数
    'epsilon': 1e-4,        # loss计算中epsilon数值
    'batch_size': 8,        # batch size
    'ckpt_interval': 2,     # 保存ckpt的间隔
    'lambda_inside_score_loss': 4.0,            # inside_score_loss的系数
    'lambda_side_vertex_code_loss': 1.0,        # vertex_code_loss的系数
    "lambda_side_vertex_coord_loss": 1.0,       # vertex_coord_loss的系数
    'max_train_img_size': 256,                  # 训练时输入图片的最大宽高
    'max_predict_img_size': 256,                # 预测时输入图片的最大宽高
    'ckpt_save_max': 10,                        # 保存ckpt的最多个数
    'saved_model_file_path': './saved_model/',  # 模型保存路径
    'vgg_weights': './src/0-150_5004.ckpt',     # 预训练模型的路径
```

## 评估过程

### 评估

评估过程如下，需要在config.py中指定数据集后运行评估脚本

```bash
用法：eval.py [--device_target TARGET][--ckpt ckpt_filename]
               [--method  DATASET_TYPE][--path img_filename]

选项：
  --device_target       评估后端类型，Ascend或GPU，默认为Ascend。
  --ckpt                checkpoint 文件名
  --method              评估方式
  --path                如果评估方式为pred，需要放入待预测的图片路径
```

上述python命令在后台运行，可通过`output.eval.log`文件查看结果。

## 性能

### 训练性能

按照config.py的默认参数进行训练
| 参数           | single GPU                                  | 8 GPUs                                      |
| -------------------------- | ---------------------------------------------- |------------------------------------|
| 模型版本                | AdvancedEAST                                          | AdvancedEAST                                           |
| 资源                   | Tesla V100-32G    |Tesla V100-32G x 8                                 |
| MindSpore版本        | 1.1.1                                  |1.1.1                                             |
| 数据集                | MTWI-2018                                        |MTWI-2018                                     |
| 训练参数  | epoch=24, steps=1012, batch_size = 8, lr=1e-3   |epoch=144, steps=1012, batch_size = 8, lr=1e-3  |
| 优化器                  | AdamWeightDecay                                                        | AdamWeightDecay                 |
| 损失函数 | QuadLoss | QuadLoss |
| 输出              |  3x64x64矩阵                                               |      3x64x64矩阵                  |
| 损失             | 0.01                                          |1.5~2.0                                          |
| 速度 | 60 毫秒/步，60 秒/epoch | 60毫秒/步，8秒/epoch |
| 总时长 | 25.3分钟 | 18.75分钟 |
| 调优检查点 | 172.3 MB（.ckpt 文件）                                           |    172.3 MB（.ckpt 文件）               |

### 评估性能

按照config.py 中的默认参数进行评估
| 参数  | single GPU               | 8 GPUs|
| ------------------- | --------------------------- |---------------------|
| 模型版本      | AdvancedEAST                        |    AdvancedEAST                        |
| 资源        | Tesla V100-32G                  |   Tesla V100-32G x 8                         |
| MindSpore版本   | 1.1.1                 |1.1.1                     |
| 数据集 | 900张图像 | 900张图像 |
| batch_size          |   8                        |    8                          |
| 输出 | precision, recall, F score | precision, recall, F score |
| 性能表现 | 84.84% 35.35% 45.96% |84.74% 35.15% 45.83% |