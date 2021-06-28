# Contents

- [EfficientNet-B0 Description](#efficientnet-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Script Parameters](#script-parameters)
    - [Training Process](#training-process)
    - [Evaluation Process](#evaluation-process)
- [Model Description](#model-description)
    - [Performance](#performance)
        - [Training Performance](#evaluation-performance)
        - [Inference Performance](#evaluation-performance)
- [ModelZoo Homepage](#modelzoo-homepage)

# [EfficientNet-B0 Description](#contents)

[Paper](https://arxiv.org/abs/1905.11946): Mingxing Tan, Quoc V. Le. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. 2019.

# [Model architecture](#contents)

The overall network architecture of EfficientNet-B0 is show below:

[Link](https://arxiv.org/abs/1905.11946)

# [Dataset](#contents)

Dataset used: 
1. [ImageNet](http://www.image-net.org/)
    - Dataset size: ~125G, 133W colorful images in 1000 classes
      - Train: 120G, 128W images
      - Test: 5G, 5W images
    - Data format: RGB images.
2. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
    - Dataset size: ~180MB, 6W colorful images in 10 classes
      - Train: 150MB, 5W images
      - Test: 30MB, 1W images
    - Data format: RGB images.      

Note: Data will be processed in src/dataset.py

# [Environment Requirements](#contents)

- Hardware CPU/GPU
    - Prepare hardware environment with CPU/GPU processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Script description](#contents)

## [Script and sample code](#contents)

```
.
└─efficientnet
  ├─README.md
  ├─scripts
    ├─run_standalone_train.sh         # launch standalone training with cpu/gpu platform(1p)
    ├─run_distribute_train_for_gpu.sh # launch distributed training with gpu platform(8p)
    └─run_eval.sh                     # launch evaluating with cpu/gpu platform
  ├─src
    ├─config.py                       # parameter configuration
    ├─dataset.py                      # data preprocessing
    ├─efficientnet.py                 # network definition
    ├─loss.py                         # Customized loss function
    ├─transform_utils.py              # random augment utils
    ├─transform.py                    # random augment class
├─eval.py                             # eval net
└─train.py                            # train net

```

## [Script Parameters](#contents)

Parameters for both training and evaluating can be set in config.py.

1. ImageNet Config for GPU:
```python
'random_seed': 1,                # fix random seed
'model': 'efficientnet_b0',      # model name
'drop': 0.2,                     # dropout rate
'drop_connect': 0.2,             # drop connect rate
'opt_eps': 0.001,                # optimizer epsilon
'lr': 0.064,                     # learning rate LR
'batch_size': 128,               # batch size
'decay_epochs': 2.4,             # epoch interval to decay LR
'warmup_epochs': 5,              # epochs to warmup LR
'decay_rate': 0.97,              # LR decay rate
'weight_decay': 1e-5,            # weight decay
'epochs': 600,                   # number of epochs to train
'workers': 8,                    # number of data processing processes
'amp_level': 'O0',               # amp level
'opt': 'rmsprop',                # optimizer
'num_classes': 1000,             # number of classes
'gp': 'avg',                     # type of global pool, "avg", "max", "avgmax", "avgmaxc"
'momentum': 0.9,                 # optimizer momentum
'warmup_lr_init': 0.0001,        # init warmup LR
'smoothing': 0.1,                # label smoothing factor
'bn_tf': False,                  # use Tensorflow BatchNorm defaults
'keep_checkpoint_max': 10,       # max number ckpts to keep
'loss_scale': 1024,              # loss scale
'resume_start_epoch': 0,         # resume start epoch
```

2. CIFAR-10 Config for CPU/GPU
```python
'random_seed': 1,                # fix random seed
'model': 'efficientnet_b0',      # model name
'drop': 0.2,                     # dropout rate
'drop_connect': 0.2,             # drop connect rate
'opt_eps': 0.0001,               # optimizer epsilon
'lr': 0.0002,                    # learning rate LR
'batch_size': 32,                # batch size
'decay_epochs': 2.4,             # epoch interval to decay LR
'warmup_epochs': 5,              # epochs to warmup LR
'decay_rate': 0.97,              # LR decay rate
'weight_decay': 1e-5,            # weight decay
'epochs': 150,                   # number of epochs to train
'workers': 8,                    # number of data processing processes
'amp_level': 'O0',               # amp level
'opt': 'rmsprop',                # optimizer
'num_classes': 10,               # number of classes
'gp': 'avg',                     # type of global pool, "avg", "max", "avgmax", "avgmaxc"
'momentum': 0.9,                 # optimizer momentum
'warmup_lr_init': 0.0001,        # init warmup LR
'smoothing': 0.1,                # label smoothing factor
'bn_tf': False,                  # use Tensorflow BatchNorm defaults
'keep_checkpoint_max': 10,       # max number ckpts to keep
'loss_scale': 1024,              # loss scale
'resume_start_epoch': 0,         # resume start epoch
```

## [Training Process](#contents)

### Usage

```bash
CPU/GPU:
    # distribute training example(8p)
    sh run_distribute_train_for_gpu.sh [DEVICE_NUM] [VISIABLE_DEVICES(0,1,2,3,4,5,6,7)] [DATASET_TYPE] [DATASET_PATH] [PRETRAINED_CKPT_PATH](optional)
    # standalone training
    sh run_standalone_train.sh [DATASET_TYPE] [DATASET_PATH] [PLATFORM] [PRETRAINED_CKPT_PATH](optional)
```

### Launch

```bash
# distributed training example(8p) for GPU
cd scripts
sh run_distribute_train_for_gpu.sh 8 0,1,2,3,4,5,6,7 ImageNet /dataset/train
# standalone training example for CPU/GPU
cd scripts
sh run_standalone_train_for_gpu.sh ImageNet /dataset/train GPU
```

You can find checkpoint file together with result in log.

## [Evaluation Process](#contents)

### Usage

```bash
# Evaluation
sh run_eval.sh [DATASET_TYPE] [DATASET_PATH] [PLATFORM] [PRETRAINED_CKPT_PATH]
```

#### Launch

```bash
# Evaluation with checkpoint for GPU
cd scripts
sh run_eval_for.sh ImageNet /dataset/eval GPU ./checkpoint/efficientnet_b0-600_1251.ckpt
```

#### Result

Evaluation result will be stored in the scripts path. Under this, you can find result like the following in log.

```
acc=76.96%(TOP1)
```

# [Model description](#contents)

## [Performance in ImageNet](#contents)

### Training Performance

| Parameters                 | efficientnet_b0           |
| -------------------------- | ------------------------- |
| Resource                   | NV SMX2 V100-32G          |
| uploaded Date              | 10/26/2020                |
| MindSpore Version          | 1.0.0                     |
| Dataset                    | ImageNet                  |
| Training Parameters        | src/config.py             |
| Optimizer                  | rmsprop                   |
| Loss Function              | LabelSmoothingCrossEntropy |
| Loss                       | 1.8886                    |
| Accuracy                   | 76.96%(TOP1)               |
| Total time                 | 132 h 8ps                 |
| Checkpoint for Fine tuning | 64 M(.ckpt file)         |

### Inference Performance

| Parameters        |                  |
| ----------------- | ---------------- |
| Resource          | NV SMX2 V100-32G |
| uploaded Date     | 10/26/2020       |
| MindSpore Version | 1.0.0            |
| Dataset           | ImageNet         |
| batch_size        | 128              |
| outputs           | probability      |
| Accuracy          | acc=76.96%(TOP1) |



## [Performance in CIFAR-10](#contents)

### Training Performance

| Parameters                 | efficientnet_b0            |
| -------------------------- | -------------------------- |
| Resource                   | NV GTX 1080Ti-12G          |
| uploaded Date              | 06/28/2021                 |
| MindSpore Version          | 1.3.0                      |
| DataseCIFAR                | CIFAR-10                   |
| Training Parameters        | src/config.py              |
| Optimizer                  | rmsprop                    |
| Loss Function              | LabelSmoothingCrossEntropy |
| Loss                       | 1.2773                     |
| Accuracy                   | 97.75%(TOP1)                    |
| Total time                 | 2 h 4ps                  |
| Checkpoint for Fine tuning | 47 M(.ckpt file)           |

### Inference Performance

| Parameters        |                  |
| ----------------- | ---------------- |
| Resource          | NV GTX 1080Ti-12G|
| uploaded Date     | 06/28/2021       |
| MindSpore Version | 1.3.0            |
| Dataset           | CIFAR-10         |
| batch_size        | 128              |
| outputs           | probability      |
| Accuracy          | acc=93.12%(TOP1) |

# 

# [ModelZoo Homepage](#contents)

Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).
