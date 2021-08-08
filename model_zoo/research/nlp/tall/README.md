<TOC>

# TALL

TALL: Temporal Activity Localization via Language Query论文的MindSpore框架实现。论文链接：[TALL](https://openaccess.thecvf.com/content_iccv_2017/html/Gao_TALL_Temporal_Activity_ICCV_2017_paper.html)

本实现参考了原作者的[TensorFlow版本](https://github.com/jiyanggao/TALL)和iworldtong的[Pytorch版本](https://github.com/iworldtong/TALL.pytorch)。

## 数据集

本项目使用TACoS数据集实验。

首先下载TACoS的C3D特征的 [训练集](https://drive.google.com/file/d/1zQp0aYGFCm8PqqHOh4UtXfy2U3pJMBeu/view?usp=sharing) 和 [测试集](https://drive.google.com/file/d/1zC-UrspRf42Qiu5prQw4fQrbgLQfJN-P/view?usp=sharing)，解压，记住数据集存放路径{data_path}；

然后在[此处](https://drive.google.com/file/d/1HF-hNFPvLrHwI5O7YvYKZWTeTxC5Mg1K/view?usp=sharing)下载TACoS数据集的Skip-thought sentence embeddings，在{data_path}创建exp_data文件夹，并将其解压到该文件夹里。

## 依赖

#### 硬件

- Ascend

#### 软件

- Python == 3.7.5
- mindspore-ascend == 1.2.0

## 脚本说明

```
.tall
├── eval.py                                 # 测试集精度评估，由run_eval.sh调用
├── export.py                               # 将mindspore模型导出为其他格式
├── README.md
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

## 脚本参数

train.py和config.py的主要参数及其意义

```
-----------------train.py--------------------------
"device_target": Ascend  # 运行平台，默认为Ascend
"device_id": 0           # 设备ID，默认为0号设备
"run_distribute"         # 是否分布式并行训练
"train_data_dir"         # 数据集存放目录，即上文的{data_path}
"check_point_dir"        # check_point保存路径
-----------------config.py-------------------------
"mode": "GRAPH_MODE"     # 运行模式
"train_csv_path"         # 句子特征训练集路径
"valid_csv_path"         # 句子特征验证集路径
"test_csv_path"          # 句子特征测试集路径
"train_feature_dir"      # 视频特征训练集路径
"test_feature_dir"       # 视频特征测试集路径
"nIoL": 0.15             # 样本选择中的nIoL阈值
"IoU": 0.5               # 样本选择中的IoU阈值
"max_epoch": 20          # 训练总轮数
"batch_size": 64         # 每次训练传入模型的批大小
"test_batch_size": 256   # 评估测试时传入模型的最大批大小（如果一个视频的输入不足256，则补零）
"optimizer": "Momentum"  # 优化器
"lr": 2e-5               # 学习率
"visual_dim": 4096 * 3   # CTRL接收的视觉特征维数
"sentence_embed_dim":4800 # CTRL接收的句子特征维数
"semantic_dim": 1024     # CTRL语义特征维数
"middle_layer_dim": 1024 # CTRL中间层特征维数
"lambda_reg": 0.01       # 定位损失与对齐损失的平衡系数
----------------run_standalone_train.sh--------------
$1:[DEVICE_TARGET]       # 运行平台
$2:[TRAIN_DATA_DIR]      # 数据集存放目录，即上文的{data_path}
----------------run_distribute_train.sh-----------------
$1:[RANK_TABLE_FILE]     # 并行训练配置文件路径
$2:[TRAIN_DATA_DIR]      # 数据集存放目录，即上文的{data_path}
----------------run_eval.sh---------------------------
$1:[CHECKPOINT_PATH]     # 模型参数存放路径
$2:[DEVICE_TARGET]       # 运行平台
$3:[EVAL_DATA_DIR]       # 数据集存放目录
```

## 训练

### Ascend单卡训练

调用run_standalone_train.sh进行单卡训练，其中[data_path]为训练集存放路径。

```shell
bash ./scripts/run_standalone_train.sh 'Ascend' [data_path]
```

### Ascend八卡训练

首先调用create_rank_table_file.sh脚本生成配置文件hccl_8p_01234567_127.0.0.1.json

```bash
bash ./scripts/create_rank_table_file.sh
```

然后调用分布式训练脚本run_distribute_train.sh开始训练，其中'hccl_8p_01234567_127.0.0.1.json'是上一步生成的配置文件，[data_path]为训练集存放路径。

```bash
bash ./scripts/run_distribute_train.sh 'hccl_8p_01234567_127.0.0.1.json' [data_path]
```

## 评估

调用run_eval.sh对上一步训练得到的模型进行评估，其中[checkpoint_path]为训练过程中保存的模型参数路径，[data_path]为测试集存放路径。

```bash
bash ./scripts/run_eval.sh [checkpoint_path] 'Ascend' [data_path]
```

## 性能

CTRL(reg-np)在TACoS数据集上的性能

| IoU  | R@1   | R@5   | R@10  |
| ---- | ----- | ----- | ----- |
| 0.1  | 25.91 | 49.33 | 61.16 |
| 0.3  | 20.08 | 35.98 | 43.42 |
| 0.5  | 14.74 | 26.11 | 30.64 |

与原论文对比：

|        | R@1<br />IoU=0.5 | R@1<br />IoU=0.3 | R@1<br />IoU=0.1 | R@5<br />IoU=0.5 | R@5<br />IoU=0.3 | R@5<br />IoU=0.1 |
| ------ | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| 原论文 | 13.30            | 18.32            | 24.32            | 25.42            | **36.69**        | 48.73            |
| 本项目 | **14.74**        | **20.08**        | **25.91**        | **26.11**        | 35.98            | **49.33**        |

## 随机情况说明

train.py中设置了随机种子，以避免训练过程中的随机性。

## ModeZoo 主页

请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).