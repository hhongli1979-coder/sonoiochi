# 目录  
- [目录](#content) 
  - [TALL说明](#TALL说明) 
  - [数据集](#数据集)
  - [环境要求](#环境要求)
  - [快速入门](#快速入门)
  - [脚本说明](#脚本说明)
    - [脚本及样例代码](#脚本及样例代码)
    - [脚本参数](#脚本参数)
    - [训练过程](#训练过程)
      - [Ascend单卡训练](#Ascend单卡训练)
      - [Ascend分布式并行训练](#Ascend分布式并行训练)
      - [结果](#结果)
    - [评估过程](#评估过程)
      - [运行](#运行)
      - [结果](#结果)
    - [推理过程](#推理过程)
      - [导出MindIR](#导出MindIR)
      - [在Ascend310执行推理](#在Ascend310执行推理)
  - [模型描述](#模型描述)
    - [性能](#性能)
      - [训练性能](#训练性能)
      - [推理性能](#推理性能)
  - [随机情况说明](#随机情况说明)
  - [ModelZoo主页](#ModelZoo主页)



## [TALL说明](#目录)

TALL: Temporal Activity Localization via Language Query论文的MindSpore框架实现。

TALL是一个通过语句提问定位视频片段的模型，它融合了语言模态和视觉模态的特征，对视频片段进行回归定位。论文链接：[TALL](https://openaccess.thecvf.com/content_iccv_2017/html/Gao_TALL_Temporal_Activity_ICCV_2017_paper.html)。

本实现参考了原作者的[TensorFlow版本](https://github.com/jiyanggao/TALL)和iworldtong的[Pytorch版本](https://github.com/iworldtong/TALL.pytorch)。

## [数据集](#目录)

本项目使用TACoS数据集实验。

首先下载TACoS的C3D特征的 [训练集](https://drive.google.com/file/d/1zQp0aYGFCm8PqqHOh4UtXfy2U3pJMBeu/view?usp=sharing) 和 [测试集](https://drive.google.com/file/d/1zC-UrspRf42Qiu5prQw4fQrbgLQfJN-P/view?usp=sharing)，下载后解压，记住数据集存放路径[data_path]；

然后在[此处](https://drive.google.com/file/d/1HF-hNFPvLrHwI5O7YvYKZWTeTxC5Mg1K/view?usp=sharing)下载TACoS数据集的Skip-thought sentence embeddings，在[data_path]创建exp_data文件夹，并将其解压到该文件夹里。

## [环境要求](#目录)

- 硬件
  - Ascend

- 框架
  - [MindSpore](https://www.mindspore.cn/install)
- 如需查看详情，请参见如下资源：
  - [MindSpore教程](https://www.mindspore.cn/tutorials/zh-CN/master/index.html)
  - [MindSpore Python API](https://www.mindspore.cn/docs/api/zh-CN/master/index.html)

## [快速入门](#目录)

通过官方网站安装MindSpore后，您可以按照如下步骤进行训练和评估：

```shell script
# Ascend分布式训练
bash run_distribute_train.sh [RANK_TABLE_FILE] [TRAIN_DATA_DIR]
```

```shell script
# Ascend单卡训练
bash run_standalone_train.sh [DEVICE_TARGET] [TRAIN_DATA_DIR]
```

```shell script
# Ascend处理器环境运行eval
bash run_eval.sh [CHECKPOINT_PATH] [DEVICE_TARGET] [EVAL_DATA_DIR]
```

## [脚本说明](#目录)

### [脚本及样例代码](#目录)

```
.tall
├── eval.py                                 # 测试集精度评估，由run_eval.sh调用
├── export.py                               # 将mindspore模型导出为其他格式
├── README.md                               # TALL相关说明
├── scripts
│   ├── create_rank_table_file.sh           # 八卡训练时，调用hccl_tools生成配置文件
│   ├── run_distribute_train.sh             # 八卡训练脚本
│   ├── run_eval.sh                         # 评估脚本
│   └── run_standalone_train.sh             # 单卡训练脚本
├── src
│   ├── config.py                           # 模型配置文件
│   ├── ctrl.py                             # CTRL模型搭建
│   ├── dataset.py                          # 数据集加载
│   ├── hccl_tools.py                       # 生成配置文件
│   └── utils.py
└── train.py                                # 模型训练代码
```

### [脚本参数](#目录)

主要参数如下

```
-----------------train.py--------------------------
"device_target": Ascend  # 运行平台，默认为Ascend
"device_id": 0           # 设备ID，默认为0号设备
"run_distribute"         # 是否分布式并行训练
"train_data_dir"         # 数据集存放目录，即上文的[data_path]
"check_point_dir"        # check_point保存路径
-----------------config.py-------------------------
"seed": 2021             # 随机种子
"mode": "GRAPH_MODE"     # 运行模式
"train_csv_path"         # 句子特征训练集路径
"valid_csv_path"         # 句子特征验证集路径
"test_csv_path"          # 句子特征测试集路径
"train_feature_dir"      # 视频特征训练集路径
"test_feature_dir"       # 视频特征测试集路径
"nIoL": 0.15             # 样本选择中的nIoL阈值
"IoU": 0.5               # 样本选择中的IoU阈值
"max_epoch": 3           # 训练总轮数
"batch_size": 64         # 每次训练传入模型的批大小
"test_batch_size": 128   # 评估测试时传入模型的最大批大小（如果一个视频的输入不足256，则补零）
"save_checkpoint_steps"  # 每多少步保存一次checkpoint
"keep_checkpoint_max"    # 最多同时存在几个checkpoint
"optimizer": "Adam"      # 优化器
"lr": 2e-5               # 学习率
"visual_dim": 4096 * 3   # CTRL接收的视觉特征维数
"sentence_embed_dim":4800 # CTRL接收的句子特征维数
"semantic_dim": 1024     # CTRL语义特征维数
"middle_layer_dim": 1024 # CTRL中间层特征维数
"lambda_reg": 0.01       # 定位损失与对齐损失的平衡系数
----------------run_standalone_train.sh--------------
$1:[DEVICE_TARGET]       # 运行平台
$2:[TRAIN_DATA_DIR]      # 数据集存放目录，即上文的[data_path]
----------------run_distribute_train.sh-----------------
$1:[RANK_TABLE_FILE]     # 并行训练配置文件路径
$2:[TRAIN_DATA_DIR]      # 数据集存放目录，即上文的[data_path]
----------------run_eval.sh---------------------------
$1:[CHECKPOINT_PATH]     # 模型参数存放路径
$2:[DEVICE_TARGET]       # 运行平台
$3:[EVAL_DATA_DIR]       # 数据集存放目录
```

### [训练过程](#目录)

#### [Ascend单卡训练](#目录)

运行run_standalone_train.sh进行单卡训练

```shell
bash run_standalone_train.sh [DEVICE_TARGET] [TRAIN_DATA_DIR]
```

此脚本需要两个参数。

- `DEVICE_TARGET`：训练设备，应设置为'Ascend'。
- `TRAIN_DATA_DIR`：数据集路径，即上文的[data_path]。

#### [Ascend分布式并行训练](#目录)

运行分布式训练脚本run_distribute_train.sh进行分布式并行训练

```bash
bash run_distribute_train.sh [RANK_TABLE_FILE] [TRAIN_DATA_DIR]
```

此脚本需要两个参数。

- `RANK_TABLE_FILE`：[rank_table.json](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools)的路径。最好使用绝对路径。
- `TRAIN_DATA_DIR`：数据集路径，即上文的[data_path]。

#### [结果](#目录)

ckpt 文件将存储在当前路径下，训练结果和错误提示信息默认输出至 `train.log` 中，示例如下：

```
Set Context...
Done.
Get Dataset...
Done.
Get Model...
Done.
Train Model...
epoch: 1 step: 1, loss is 0.52051747
epoch: 1 step: 2, loss is 0.29092366
epoch: 1 step: 3, loss is 0.3989372
epoch: 1 step: 4, loss is 0.37756115
epoch: 1 step: 5, loss is 0.27468005
epoch: 1 step: 6, loss is 0.34901503

[...]

Done.
Save CTRL Model...
Done.
End.
```

### [评估过程](#目录)

#### [运行](#目录)

运行run_eval.sh对训练得到的模型进行评估。

```bash
sh run_eval.sh [CHECKPOINT_PATH] [DEVICE_TARGET] [EVAL_DATA_DIR]
```

此脚本需要三个参数。

- `CHECKPOINT_PATH`：检查点文件的绝对路径。
- `DEVICE_TARGET`：训练设备，应设置为'Ascend'。
- `EVAL_DATA_DIR`：数据集路径，即上文的[data_path]。

#### [结果](#目录)

评估结果和错误提示信息默认输出至 `eval.log` 中，示例如下：

```
Set Context...
Done.
Get Dataset...
Done.
Get Model...
loading /home/yuanyibo/mindspore/model_zoo/research/nlp/tall/logs/08-17_21-21/latest.ckpt...
Done.
Start eval...
Test movie: s27-d50.avi....loading movie data
sentences: 99
clips: 136
s27-d50.avi IoU=0.1, R@10: 1.0; IoU=0.1, R@5: 0.9595959595959596; IoU=0.1, R@1: 0.494949494949495
s27-d50.avi IoU=0.3, R@10: 0.98989898989899; IoU=0.3, R@5: 0.8585858585858586; IoU=0.3, R@1: 0.3838383838383838
s27-d50.avi IoU=0.5, R@10: 0.7272727272727273; IoU=0.5, R@5: 0.6666666666666666; IoU=0.5, R@1: 0.3434343434343434
Test movie: s30-d41.avi....loading movie data
[...]
```

### [推理过程](#目录)

#### [导出MindIR](#目录)

可以使用 `export.py` 脚本进行模型导出

```
python export.py --checkpoint_path [CKPT_PATH] --file_name [FILE_NAME] --file_format [FILE_FORMAT]
```

参数checkpoint_path为必填项，
`EXPORT_FORMAT` 必须在 ["AIR", "MINDIR"]中选择。

#### [在Ascend310执行推理](#目录)

尚未实现。

## [模型描述](#目录)

### [性能](#目录)

#### [训练性能](#目录)

| 参数               | Ascend                                         |
| ------------------ | ---------------------------------------------- |
| 模型名称           | TALL                                           |
| 运行环境           | Ascend 910；CPU： 2.60GHz，192核；内存：755 GB |
| 上传时间           | 2021-08-19                                     |
| MindSpore版本      | 1.2.0                                          |
| 数据集             | TACoS                                          |
| 训练参数           | 详见 config.py                                 |
| 优化器             | Momentum                                       |
| 损失函数           | AlignLoss，Smooth L1                           |
| 速度               | 190.731 ms / step                              |
| 训练总时间         | 5.2 min                                        |
| 召回率 R@5 IoU=0.1 | 51.1%                                          |
| 参数量             | 22750211                                       |

#### [推理性能](#目录)

尚未实现。

## [随机情况说明](#目录)

config.py可以设置随机种子，以避免训练过程中的随机性。

## [ModeZoo 主页](#目录)

请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).