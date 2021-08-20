# Contents

[Contents](#content)

  [TALL](#tall)

  [Dataset](#Dataset)

  [Environmental Requirements](#Environmental Requirements)

  [Quick Start](#Quick Start)

  [Script Description](#Script Description)

  [Script and Sample Code](#Script and Sample Code)

​    [Script Parameters](#Script Parameters)

​    [Training Process](#Training Process)

​      [Ascend Standalone training](#Ascend Standalone training)

​      [Ascend Distribute training](#Ascend Distribute training)

​      [Output](#Output)

​    [Evaluation Process](#Evaluation Process)

​      [Run](#Run)

​      [Output](#Output)

​    [Inference Process](#Inference Process)

​      [Export MindIR](#Export MindIR)

​      [Inference on Ascend310](#Inference on Ascend310)

  [Model Description](#Model Description)

​    [Performance](#Performance)

​      [Training performance](#Training performance)

​      [Inference performance](#Inference performance)

  [Description of Random Situation](#Description of Random Situation)

  [ModelZoo Homepage](#ModelZoo Homepage)

## [TALL](#contents)

TALL: Temporal Activity Localization via Language Query MindSpore framework implementation.

TALL is a model for locating video clips through sentence questions. It combines the characteristics of language modality and visual modality to perform regression positioning on video clips. Paper link:[TALL](https://openaccess.thecvf.com/content_iccv_2017/html/Gao_TALL_Temporal_Activity_ICCV_2017_paper.html)。

This implementation refers to the original author's [TensorFlow version](https://github.com/jiyanggao/TALL) and iworldtong's [Pytorch version](https://github.com/iworldtong/TALL.pytorch).

## [Dataset](#contents)

This project uses the TACoS data set experiment.

First download the [training set](https://drive.google.com/file/d/1zQp0aYGFCm8PqqHOh4UtXfy2U3pJMBeu/view?usp=sharing) and [test set](https://drive.google.com/file/d/1zC-UrspRf42Qiu5prQw4fQrbgLQfJN-P/view?usp=sharing) of the C3D feature of TACoS, unzip it after downloading, and remember the data set storage path [data_path];

Then download the Skip-thought sentence embeddings of the TACoS data set [here](https://drive.google.com/file/d/1HF-hNFPvLrHwI5O7YvYKZWTeTxC5Mg1K/view?usp=sharing), create an exp_data folder in [data_path], and unzip it into this folder.

## [Environmental Requirements](#contents)

- Hardware
  - Ascend
- Frame
  - [MindSpore](https://www.mindspore.cn/install)
- For details, please refer to the following resources：
  - [MindSpore tutorial](https://www.mindspore.cn/tutorials/zh-CN/master/index.html)
  - [MindSpore Python API](https://www.mindspore.cn/docs/api/zh-CN/master/index.html)

## [Quick Start](#contents)

After installing MindSpore through the official website, you can follow the steps below for training and evaluation:

```shell script
# Ascend Distribute training
bash run_distribute_train.sh [RANK_TABLE_FILE] [TRAIN_DATA_DIR]
```

```shell script
# Ascend standalone training
bash run_standalone_train.sh [DEVICE_TARGET] [TRAIN_DATA_DIR]
```

```shell script
# Ascend evaluation
bash run_eval.sh [CHECKPOINT_PATH] [DEVICE_TARGET] [EVAL_DATA_DIR]
```

## [Script Description](#contents)

### [Script and Sample Code](#contents)

```shell script
.tall
├── eval.py                                 # Test set accuracy evaluation, called by run_eval.sh
├── export.py                               # Export mindspore models to other formats
├── README.md
├── scripts
│   ├── run_distribute_train.sh             # Distributed training script
│   ├── run_eval.sh                         # Evaluation script
│   └── run_standalone_train.sh             # Training script
├── src
│   ├── config.py                           # Model configuration file
│   ├── ctrl.py                             # CTRL model building
│   ├── dataset.py                          # Dataset loading
│   └── utils.py
└── train.py                                # Model training code
```

### [Script Parameters](#contents)

The main parameters of train.py and config.py and their meaning

```shell script
-----------------train.py--------------------------
"device_target": Ascend  # Operating platform, the default is Ascend
"device_id": 0           # Device ID, default is device 0
"run_distribute"         # Whether to Distribute Parallel Training
"train_data_dir"         # The data set storage directory, which is [data_path] above
"check_point_dir"        # check_point save path
-----------------config.py-------------------------
"mode": "GRAPH_MODE"     # Operating mode
"train_csv_path"         # Sentence feature train set path
"valid_csv_path"         # Sentence feature validation set path
"test_csv_path"          # Sentence feature test set path
"train_feature_dir"      # Video feature train set path
"test_feature_dir"       # Video feature test set path
"nIoL": 0.15             # nIoL threshold in sample selection
"IoU": 0.5               # IoU threshold in sample selection
"max_epoch": 3           # Total number of training rounds
"batch_size": 64         # The batch size of the incoming model for each training
"test_batch_size": 128   # The maximum batch size passed into the model during the evaluation test
"optimizer": "Adam"      # Optimizer
"lr": 2e-5               # Learning rate
"visual_dim": 4096 * 3   # Visual feature dimension
"sentence_embed_dim":4800 # Sentence feature dimension
"semantic_dim": 1024     # Semantic feature dimension
"middle_layer_dim": 1024 # Middle layer feature dimension
"lambda_reg": 0.01       # Balance factor of location loss and alignment loss
----------------run_standalone_train.sh--------------
$1:[DEVICE_TARGET]       # Operating platform
$2:[TRAIN_DATA_DIR]      # The data set storage directory, which is [data_path] above
----------------run_distribute_train.sh-----------------
$1:[RANK_TABLE_FILE]     # Parallel training configuration file path
$2:[TRAIN_DATA_DIR]      # The data set storage directory, which is [data_path] above
----------------run_eval.sh---------------------------
$1:[CHECKPOINT_PATH]     # Model parameter storage path
$2:[DEVICE_TARGET]       # Operating platform
$3:[EVAL_DATA_DIR]       # The data set storage directory, which is [data_path] above
```

### [Training Process](#contents)

#### [Ascend Standalone training](#contents)

Run run_standalone_train.sh for standalone training

```shell
bash run_standalone_train.sh [DEVICE_TARGET] [TRAIN_DATA_DIR]
```

This script requires two parameters.

- `DEVICE_TARGET`：Training equipment should be set to'Ascend'.
- `TRAIN_DATA_DIR`：The dataset path, which is [data_path] above.

#### [Ascend Distribute training](#contents)

Run the distributed training script run_distribute_train.sh to start training

```shell script
bash run_distribute_train.sh [RANK_TABLE_FILE] [TRAIN_DATA_DIR]
```

This script requires two parameters.

- `RANK_TABLE_FILE`：The path of [rank_table.json](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools). It is best to use absolute paths.
- `TRAIN_DATA_DIR`：The dataset path, which is [data_path] above.

#### [Output](#contents)

The checkpoint file will be stored in the current path, and the training results and error messages will be output to train.log by default. Examples are as follows:

```shell script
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

### [Evaluation Process](#contents)

#### [Run](#contents)

Run the run_eval.sh to evaluate the model trained in the previous step.

```bash
sh run_eval.sh [CHECKPOINT_PATH] [DEVICE_TARGET] [EVAL_DATA_DIR]
```

This script requires three parameters.

- `CHECKPOINT_PATH`：The absolute path of the checkpoint file.
- `DEVICE_TARGET`：Training equipment should be set to'Ascend'.
- `EVAL_DATA_DIR`：The dataset path, which is [data_path] above.

#### [Output](#contents)

```shell script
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

### [Inference Process](#contents)

#### [Export MindIR](#contents)

You can use the export.py script to export the model

```shell script
python export.py --checkpoint_path [CKPT_PATH] --file_name [FILE_NAME] --file_format [FILE_FORMAT]
```

The parameter checkpoint_path is required, and `EXPORT_FORMAT `must be selected in ["AIR", "MINDIR"].

#### [Inference on Ascend310](#contents)

Not yet implemented.

## [Model Description](#contents)

### [Performance](#contents)

#### [Training performance](#contents)

| Parameters          | Ascend                                           |
| ------------------- | ------------------------------------------------ |
| Model Version       | TALL                                             |
| Resource            | Ascend 910；CPU：2.60GHz, 192 cores; RAM: 755 GB |
| uploaded Date       | 2021-08-19                                       |
| MindSpore Version   | 1.2.0                                            |
| Dataset             | TACoS                                            |
| Training Parameters | See config.py for details                        |
| Optimizer           | Adam                                             |
| Loss Function       | AlignLoss，Smooth L1                             |
| Speed               | 190.731 ms / step                                |
| Total time          | 5.2 min                                          |
| R@5 IoU=0.1         | 51.1%                                            |
| Parameters          | 22750211                                         |

#### [Inference performance](#contents)

Not yet implemented.

## [Description of Random Situation](#contents)

config.py can set a random seed to avoid randomness in the training process.

## [ModelZoo Homepage](#contents)

Please visit the official website [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).

