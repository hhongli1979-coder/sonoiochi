# High-resolution networks (HRNets) for Semantic Segmentation

## Contents
* [Contents](#contents)
* [Introduction](#introduction)
* [Segmentation models](#segmentation-models)
  * [Model](#model)
* [Quick start](#quick-start)
  * [Install](#install)
  * [Data preparation](#data-preparation)
  * [Training and evaluation](#training-and-evaluation)
* [Reference](#reference)
## Introduction

This is the MindSpore version code of [high-resolution representations for Semantic Segmentation](https://arxiv.org/abs/1904.04514). 

We augment the HRNet with a very simple segmentation head shown in the figure below. We aggregate the output representations at four different resolutions, and then use a 1x1 convolutions to fuse these representations. The output representations is fed into the classifier. We evaluate our methods on dataset Cityscapes.

![HRNet-v2-seg](figures/seg-hrnet.png)

## Segmentation models

The model is initialized by the weights pretrained on the ImageNet. You can download the pretrained model from [j5rg](https://pan.baidu.com/s/1goeT9vH54if2SVGgXxjORQ).

This checkpoint file is not obtained through training MindSpore version HRNet for classification on ImageNet, but converted from the [official pytorch checkpoint file](https://github.com/HRNet/HRNet-Image-Classification). Nevertheless, it is really helpful to improve the accuracy. Please refer to this blog for conversion code: [Convert PyTorch checkpoint file to MindSpore](https://blog.csdn.net/weixin_41008021/article/details/119350204).

### Model

Performance on the Cityscapes dataset. The models are trained and tested with the input size of 512x1024 and 1024x2048 respectively.

We set super parameters as shown in section *Training and evaluation*. And the performance is as follow.  

|    model    | Train Set | Test Set | #Params | GFLOPs | Multi-scale | Flip | mIoU  | Link |
| :---------: | :-------: | :------: | :-----: | :----: | :---------: | :--: | :---: | ---- |
| HRNetV2-W48 |   Train   |   Val    |  65.8M  | 696.2  |     No      |  No  | 79.15 |      |

## Quick start

### Install

1. Install MindSpore=r1.2
2. git clone 
3. Install dependencies: pip install -r requirements.txt

Your project tree should be look like this:

```bash
├─ seg-hrnet
│  ├─ data
│  │  ├─ cityscapes
│  │  │  ├─ leftImg8bit
│  │  │  │  └─ [original_images]
│  │  │  ├─ gtFine
│  │  │  │  └─ [label_images]
│  │  │  ├─ train.lst
│  │  │  └─ val.lst
│  ├─ src
│  │  ├─ model_utils
│  │  │  └─ moxing_adapter.py
│  │  ├─ config.py
│  │  ├─ basedataset.py
│  │  ├─ cityscapes.py
│  │  ├─ loss.py
│  │  ├─ callback.py
│  │  ├─ seg_hrnet.py
│  │  └─ utils.py
│  ├─ train_out
│  ├─ loss_log_files
│  ├─ ImageNet-pretrained-hrnet48.ckpt
│  ├─ train.py
│  └─ eval.py
```

### Data preparation

You need to download the [Cityscapes](https://www.cityscapes-dataset.com/) dataset.

Your directory tree should be look like this:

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

### Training and evaluation

Support train the model with single card or multi cards, and evaluate the model with one card on local machines and ModelArts. Support evaluating while training. Set the argument `eval_callback` to `True`, and give the argument`eval_interval` an integer, which means the epoch interval to evaluate. It will save the checkpoint, if the result is better than the current best result.

**1. Train or evaluate the model on local machines**

1. Training

   To train the model with one card.

   ```bash
   sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]
   ```
   or
   ```bash
   sh scripts/run_standalone_train.sh [DEVICE_ID] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]
   ```

   To train the model with multi cards.

   ```bash
   sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [EVAL_CALLBACK]
   ```

   or

   ```bash
   sh scripts/run_distribute_train.sh [RANK_TABLE_FILE] [DATASET_PATH] [TRAIN_OUTPUT_PATH] [CHECKPOINT_PATH] [BEGIN_EPOCH] [EVAL_CALLBACK]
   ```

   

2. Evaluation

   ```bash
   sh scripts/run_eval.sh [DEVICE_ID] [DATASET_PATH] [CHECKPOINT_PATH]
   ```

**2. Train or evaluate the model on ModelArts**

1. Training

   To train the model with multiple cards.

   | Argument       | Type | Value                                             |
   | -------------- | ---- | ------------------------------------------------- |
   | train_url      | str  | [Storage path of checkpoints.]                    |
   | data_url       | str  | [Storage path of dataset.]                        |
   | modelarts      | str  | True                                              |
   | device_target  | str  | Ascend                                            |
   | run_distribute | str  | True                                              |
   | checkpoint_url | str  | [Storage path of ImageNet pretrained checkpoint.] |
   | begin_epoch    | int  | 0                                                 |
   | end_epoch      | int  | 1000                                              |
   | eval_callback  | str  | True                                              |
   | eval_interval  | int  | 50                                                |
   
   If you want to train the model with only one card，change the argument `run_distribute` to `False`.
   
2. Evaluation

   To evaluate the model with one card.

   | Argument       | Type | Value                                                |
   | -------------- | ---- | ---------------------------------------------------- |
   | train_url      | str  | [An useless argument.]                               |
   | data_url       | str  | [Storage path of dataset.]                           |
   | device_target  | str  | Ascend                                               |
   | modelarts      | str  | True                                                 |
   | checkpoint_url | str  | [Storage path of checkpoint, ending with ".*ckpt*".] |

## Reference

[1] Deep High-Resolution Representation Learning for Visual Recognition. Jingdong Wang, Ke Sun, Tianheng Cheng, 
    Borui Jiang, Chaorui Deng, Yang Zhao, Dong Liu, Yadong Mu, Mingkui Tan, Xinggang Wang, Wenyu Liu, Bin Xiao. Accepted by TPAMI. [download](https://arxiv.org/pdf/1908.07919.pdf)
