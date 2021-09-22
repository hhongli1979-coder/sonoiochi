# Contents

- [Contents](#contents)
- [HRNet Description](#hrnet-description)
    - [Description](#description)
    - [Paper](#paper)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Script Parameters](#script-parameters)
    - [Training Process](#training-process)
        - [Usage](#usage)
            - [Running on Ascend](#running-on-ascend)
            - [Evaluation while training](#evaluation-while-training)
        - [Result](#result)
    - [Evaluation Process](#evaluation-process)
        - [Usage](#usage-1)
            - [Running on Ascend](#running-on-ascend-1)
        - [Result](#result-1)
    - [Inference Process](#inference-process)
        - [export MindIR](#export-mindir)
        - [Infer on Ascend310](#infer-on-ascend310)
        - [Result](#result)
- [Model Description](#model-description)
    - [Performance](#performance)
        - [Evaluation Performance](#evaluation-performance)
            - [HRNetV2-W48 on Cityscapes](#hrnetv2-48-on-cityscapes)
- [Description of Random Situation](#description-of-random-situation)
- [ModelZoo Homepage](#modelzoo-homepage)

# HRNet Description

## Description

HRNet is an all-round backbone, which can be used as a feature extractor in many CV tasks, such as image classification, semantic segmentation, face recognation.  The high-resolution network (HRNet) maintains high-resolution representations through the whole process by connecting high-to-low resolution convolutions in parallel and produces strong high-resolution representations by repeatedly conducting fusions across parallel convolutions.

These are examples of training HRNetV2-W48 with Cityscapes to complete the semantic segmentation task. V2 stands for the the version of head we adopted, and W48 means that the width (number of channels) of the convolutions of the first branch is 48. Training HRNetV2-W48 for 1000 epochs using 8 Ascend 910, we can reach mIoU of 0.7915.

## Paper

1. [High-Resolution Representations for Labeling Pixels and Regions](https://arxiv.org/abs/1904.04514)

# Model Architecture

The overall network architecture of HRNet is as below:

![HRNet](figures/seg-hrnet.png)

We adopt V2 head to complete semantic segmentation task. The architecture of head V2 is as below:

![head-v2](figures/head-v2.png)

# Dataset

Dataset used: [Cityscapes](https://www.cityscapes-dataset.com/)

The Cityscapes dataset contains 5, 000 high quality pixel-level finely annotated scene images. The finely-annotated images are divided into 2, 975/500/1, 525 images for training, validation and testing. There are 30 classes, and 19 classes among them are used for evaluation.

The directory structure is as follows:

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

# Environment Requirements

- Hardware (Ascend)
    - Prepare hardware environment with Ascend processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
    This is the MindSpore version code of [high-resolution representations for Semantic Segmentation](https://arxiv.org/abs/1904.04514).
- For more information, please check the resources below：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorials/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/docs/api/en/master/index.html)

# Quick Start

After installing MindSpore via the official website, you can start training and evaluation as follows:

- Running on Ascend

```bash
# Distributed training (8pcs)
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]

# Resume distributed training from a specific epoch (8pcs)
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]

# Standalone training (1pc)
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]

# Resume distribute training from a specific epoch (1pc)
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]

# Evaluation (1pc)
sh scripts/run_eval.sh [DEVICE_ID] [DATASET_PATH] [CHECKPOINT_PATH]
```

If you want to run in modelarts, please check the official documentation of [modelarts](https://support.huaweicloud.com/modelarts/), and you can start training and evaluation as follows:

```text
# Train model
1. Create a training task
2. Add the storage path of dataset
3. Add the storage path of outputs
2. Add arguments as follow:
    data_url            [Auto fill]
    train_url           [Auto fill]
    checkpoint_url      [CHECKPOINT_PATH_OBS]
    modelarts           True
    device_target       Ascend
    run_distribute      [True/False]
    eval_callback       [True/False]
    # Look up train.py for more optional arguments
3. Choose the number of processors
4. Start the task

# Evaluate model
1. Create a training task
2. Add the storage path of dataset
3. Add the storage path of outputs
2. Add arguments as follow:
    data_url            [Auto fill]
    train_url           [Auto fill]
    checkpoint_url      [CHECKPOINT_PATH_OBS]
    modelarts           True
    device_target       Ascend
3. Choose one processor
4. Start the task
```

# Script Description

## Script and Sample Code

```bash
├─ seg-hrnet
│  ├─ ascend310_infer                       # scripts for inference on ascend310
│  │  ├─ inc
│  │  │  └─ utils.py
│  │  └─ src
│  │  │  ├─ build.sh
│  │  │  ├─ CMakeLists.txt
│  │  │  ├─ main.cc
│  │  │  └─ utils.cc
│  ├─ scripts
│  │  ├─ ascend310_inference.sh             # launch ascend310 standalone inference (1pc)
│  │  ├─ run_standalone_train.sh            # launch ascend standalone training (1pc)
│  │  ├─ run_distribute_train.sh            # launch ascend distributed training (8pcs)
│  │  └─ run_eval.sh                        # launch ascend standalone evaluation (1pc)
│  ├─ data
│  │  ├─ cityscapes
│  │  │  ├─ leftImg8bit
│  │  │  │  └─ [original_images]            # original images of dataset Cityscapes
│  │  │  ├─ gtFine
│  │  │  │  └─ [label_images]               # label files of dataset Cityscapes
│  │  │  ├─ train.lst                       # Storage path list of training set
│  │  │  └─ val.lst                         # Storage path list of validation set
│  ├─ src
│  │  ├─ model_utils
│  │  │  └─ moxing_adapter.py               # moxing adapter
│  │  ├─ config.py                          # Configurations
│  │  ├─ basedataset.py                     # Base class of dataset generator
│  │  ├─ cityscapes.py                      # Cityscapes generator
│  │  ├─ loss.py                            # Loss functions
│  │  ├─ callback.py                        # Callback for inference while training
│  │  ├─ seg_hrnet.py                       # HRNet
│  │  └─ utils.py                           # Parameter initializer
│  ├─ train_out
│  ├─ export.py                             # export mindir for 310 inference
│  ├─ preprocess.py                         # dataset preprocess for 310 inference
│  ├─ postprocess.py                        # calculate mIoU for 310 inference
│  ├─ ImageNet-pretrained-hrnet48.ckpt      # Pretrained model
│  ├─ train.py                              # Train net
│  └─ eval.py                               # Evaluate net
```

## Script Parameters

Parameters for both training and evaluation can be set in config file.

```python
hrnetv2_w48_configuratiom = {
    "data_url": None,                           # Storage url of dataset in OBS
    "data_path": None,                          # Storage path of dataset on local machine
    "train_url": None,                          # Storage url of outputs in OBS
    "output_path": None,                        # Storage path of outputs on local machine
    "checkpoint_url": None,                     # Storage url of checkpoint in OBS
    "checkpoint_path": None,                    # Storage path of checkpoint on local machine
    "run_distribute": False,                    # Run distributed of not
    "device_target": "Ascend",                  # Platform
    "workers": 8,
    "modelarts": False,                         # Run on ModelArts or not
    "lr": 0.0015,                               # Base learning rate
    "lr_power": 4e-10,                          # Learning rate adjusting factor
    "save_checkpoint_epochs": 20,               # Frequency to save checkpoint
    "keep_checkpoint_max": 20,                  # The max number of checkpoint to save
    "total_epoch": 1000,                        # Total epochs
    "begin_epoch": 0,                           # Starting epoch
    "end_epoch": 1000,                          # Ending epoch
    "batchsize": 4,                             # Batch size of input during training
    "eval_callback": False,                     # Inference while training or not
    "eval_interval": 50,                        # Frequency of inference
    "train": {
        "train_list": "/train.lst",             # List of storage path of training set
        "image_size": [512, 1024],              # Image size of inputs
        "base_size": 2048,                      # Base size of image
        "multi_scale": True,                    # Scale image in a random size or not
        "flip": True,                           # Flip image or not
        "downsample_rate": 1,                   # Downsample rate
        "scale_factor": 16,                     # Scale factor
        "shuffle": True,                        # Shuffle or not
        "param_initializer": "TruncatedNormal", # Parameter initializer
        "opt_momentum": 0.9,
        "wd": 0.0005,                           # Weight decay
        "num_samples": 0
    },
    "dataset": {
        "name": "Cityscapes",                   # Name of Dataset
        "num_classes": 19,                      # Number of classes
        "ignore_label": 255,                    # Value of ignored labels
        "mean": [0.485, 0.456, 0.406],          # Mean
        "std": [0.229, 0.224, 0.225],           # Variance

    },
    "eval": {
        "eval_list": "/val.lst",                # List of storage path of training set
        "image_size": [1024, 2048],             # Image size
        "base_size": 2048,                      # Image size of inputs
        "batch_size": 1,                        # Base size of image
        "num_samples": 0,
        "flip": False,                          # Flip image or not
        "multi_scale": False,                   # Using different scales or not
        "scale_list": [1]                       # List of scalars
    },
    "model": {                                  # Configurations about model
        "name": "seg_hrnet_w48",                # Name of the model
        "extra": {
            "FINAL_CONV_KERNEL": 1,
            "STAGE1": {                         # Configurations of stage1
                "NUM_MODULES": 1,               # Number of high-resolution modules
                "NUM_BRANCHES": 1,              # Number of branches
                "BLOCK": "BOTTLENECK",          # Residual block type
                "NUM_BLOCKS": [4],              # Number of residual blocks in each branch
                "NUM_CHANNELS": [64],           # Number of channels on each branch
                "FUSE_METHOD": "SUM"            # Way to fusion
            },
            "STAGE2": {                         # Configurations of stage2
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 2,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [4, 4],
                "NUM_CHANNELS": [48, 96],
                "FUSE_METHOD": "SUM"
            },
            "STAGE3": {                         # Configurations of stage3
                "NUM_MODULES": 4,
                "NUM_BRANCHES": 3,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [4, 4, 4],
                "NUM_CHANNELS": [48, 96, 192],
                "FUSE_METHOD": "SUM"
            },
            "STAGE4": {                         # Configurations of stage4
                "NUM_MODULES": 3,
                "NUM_BRANCHES": 4,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [4, 4, 4, 4],
                "NUM_CHANNELS": [48, 96, 192, 384],
                "FUSE_METHOD": "SUM"
            }
        },
    },
    "loss": {
        "loss_scale": 10,                       # Loss scale
        "use_weights": True,
    },
}
```

## Training Process

### Usage

#### Running on Ascend

```bash
# Distributed training (8pcs)
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]

# Resume distributed training from a specific epoch (8pcs)
sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]

# Standalone training (1pc)
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]

# Resume distribute training from a specific epoch (1pc)
sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]
```

For distributed training, a hccl configuration file with JSON format needs to be created in advance.

Please follow the instructions in the link [hccn_tools](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools).

Training result will be stored in the example path, whose folder name begins with "train" or "train_parallel". Under this, you can find checkpoint file together with result like the following in log.

If you want to change device_id for standalone training, you can set environment variable `export DEVICE_ID=x`.

#### Evaluation while training

If you need evaluation while training, just give a value `True` to the argument `EVAL_CALLBACK`, the default value of which is `False`, when you execute training scripts.

### Result

Train HRNetV2-W48 with Cityscapes dataset

```text
# Distributed training result (8pcs)
epoch: 1 step: 93, loss is 0.43366703
epoch time: 402070.605 ms, per step time: 4323.340 ms
epoch: 2 step: 93, loss is 0.18313752
epoch time: 24545.020 ms, per step time: 263.925 ms
epoch: 3 step: 93, loss is 0.21468787
epoch time: 24125.228 ms, per step time: 259.411 ms
epoch: 4 step: 93, loss is 0.37483957
epoch time: 23772.640 ms, per step time: 255.620 ms
epoch: 5 step: 93, loss is 0.2204843
epoch time: 23529.092 ms, per step time: 253.001 ms
···
```

## Evaluation Process

### Usage

#### Running on Ascend

```bash
# Evaluation (1pc)
sh scripts/run_eval.sh [DEVICE_ID] [DATASET_PATH] [CHECKPOINT_PATH]
```

### Result

Evaluation result will be stored in the example path, whose folder name is "eval". Under this, you can find result like the following in log.

```text
Total number of images:  500
=========== Validation Result ===========
===> Checkpoint file:  None
===> mIoU: 0.7915385082093452
===> IoU array:
 [0.98450554 0.86698668 0.93139919 0.47847594 0.63927144 0.70170554
 0.74003379 0.82040684 0.92889511 0.62590856 0.95020489 0.84317521
 0.66020216 0.95250602 0.69239851 0.914563   0.82998989 0.67921576
 0.79938756]
=========================================
```

## Inference Process

### Export MindIR

```bash
python export.py --device_id [DEVICE_ID] --checkpoint_file [CKPT_PATH] --file_name [FILE_NAME] --file_format MINDIR --device_target Ascend
```

### Infer on Ascend310

Before inference, mindir must be exported by `export.py`. The instruction is as follow. At present, only inference with batchsize of 1 in Cityscapes dataset is supported.

```bash
sh scripts/ascend310_inference.sh [MINDIR_PATH] [DATA_PATH] [DEVICE_ID]
```

- `MINDIR_PATH` storage path of mindir
- `DATA_PATH` storage path of original Cityscapes
- `DEVICE_ID` device id

There are 3 steps in this scripts:

1. `preprocess.py` does preprocess on dataset, and stores the processed dataset in binary form in `./preprocess_Result/`.
2. `ascend310_infer/src/main.cc` does inference, and stores results of prediction in binary form in `./result_Files/`. Log is written in `infer.log`.
3. `postprocess.py` calculates mIoU. Log is written in `acc.log`.

### Result

```text
Total number of images:  500
=========== 310 Inference Result ===========
mIoU: 0.7805375699654142
IoU array:
 [0.9822263  0.85431413 0.92618458 0.47425175 0.63154809 0.66750455
 0.71864714 0.79067412 0.92372495 0.61869852 0.94185077 0.82840378
 0.64899521 0.94318618 0.6880863  0.9083234  0.82483778 0.67261768
 0.78613859]
=========================================
```

# Model Description

## Performance

### Evaluation Performance

#### HRNetV2-W48 on Cityscapes

|Parameters|Ascend 910|
|------------------------------|------------------------------|
|Model Version|HRNetV2-W48|
|Resource|Ascend 910; CPU 2.60GHz, 192 core; Memory 755G; System Euler2.8|
|Upload Data|2021-09-02|
|MindSpore Version|1.1.2|
|Dataset|Cityscapes|
|Training Parameters|epoch=1000, steps per epoch=93, batch_size = 4|
|Optimizer|SGD|
|Loss Function|Softmax Cross Entropy|
|Output|mIoU|
|Loss|0.0507812|
|Speed|256ms/step（8 pcs）|
|Total Time|6.5 hours|

# Description of Random Situation

We use random seed in train.py.

# ModelZoo Homepage

 Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).
