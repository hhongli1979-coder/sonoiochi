# EAST for Ascend

- [EAST Description](#EAST-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Features](#features)
    - [Mixed Precision](#mixed-precision)
- [Environment Requirements](#environment-requirements)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Training Process](#training-process)
    - [Evaluation Process](#evaluation-process)
        - [Evaluation](#evaluation)
- [Model Description](#model-description)
    - [Performance](#performance)  
        - [Training Performance](#evaluation-performance)
        - [Inference Performance](#evaluation-performance)
- [Description of Random Situation](#description-of-random-situation)
- [ModelZoo Homepage](#modelzoo-homepage)

# [EAST Description](#contents)

EAST is an efficient and accurate neural network architecture for  scene text detection pipeline. The method is divided into two stages: the fully convolutional network stage and the network management system fusion stage. FCN directly generates the text area, excluding redundant and time-consuming intermediate steps. This idea was proposed in the paper "EAST: An Efficient and Accurate Scene Text Detector.", published in 2017.

[Paper](https://arxiv.org/pdf/1704.03155.pdf) Xinyu Zhou, Cong Yao, He Wen, Yuzhi Wang, Shuchang Zhou, Weiran He, and Jiajun Liang Megvii Technology Inc., Beijing, China, Published in CVPR 2017.

# [Model architecture](#contents)

The network structure can be decomposed into three parts: feature extraction, feature merging and output layer.Use VGG, Resnet50 and other networks in the feature extraction layer to obtain feature map,In the feature merging part, the author actually borrowed the idea of U-net to obtain different levels of information,finally, score map and geometry map are obtained in the output layer part.

# [Dataset](#contents)

Dataset used [ICDAR 2015](https://rrc.cvc.uab.es/?ch=4&com=downloads)

- Dataset: ICDAR 2015: Focused Scene Text
    - Train: 88.5MB, 1000 images
    - Test:43.3MB, 500 images

# [Features](#contents)

# [Environment Requirements](#contents)

- Hardware（Ascend）
    - Prepare hardware environment with Ascend processor. If you want to try Ascend  , please send the [application form](https://obs-9be7.obs.cn-east-2.myhuaweicloud.com/file/other/Ascend%20Model%20Zoo%E4%BD%93%E9%AA%8C%E8%B5%84%E6%BA%90%E7%94%B3%E8%AF%B7%E8%A1%A8.docx) to ascend@huawei.com. Once approved, you can get the resources.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Script description](#contents)

## [Script and sample code](#contents)

```shell
.
└─east
  ├─README.md
  ├─scripts
    ├─run_standalone_train.sh     # launch standalone training with ascend platform(1p)
    ├─run_distribute.sh           # launch distributed training with ascend platform(8p)
    └─run_eval.sh                 # launch evaluating with ascend platform
  ├─src
    ├─dataset.py                      # data proprocessing
    ├─lr_schedule.py                  # learning rate scheduler
    ├─east.py                         # network definition
    └─utils.py                        # some functions which is commonly used
    └─distributed_sampler.py          # distributed train
    └─initializer.py                  # init
    └─logger.py                       # logger output
  ├─eval.py                           # eval net
  └─train.py                          # train net
```

## [Training process](#contents)

### Usage

- Ascend:

```bash
# distribute training example(8p)
sh run_distribute_train.sh [DATASET_PATH] [PRETRAINED_BACKBONE] [RANK_TABLE_FILE]
# standalone training
sh run_standalone_train_ascend.sh [DATASET_PATH] [PRETRAINED_BACKBONE] [DEVICE_ID]
# evaluation:
sh run_eval_ascend.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]
```

> Notes:
> RANK_TABLE_FILE can refer to [Link](https://www.mindspore.cn/tutorial/training/en/master/advanced_use/distributed_training_ascend.html) , and the device_ip can be got as [Link](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools). For large models like InceptionV4, it's better to export an external environment variable `export HCCL_CONNECT_TIMEOUT=600` to extend hccl connection checking time from the default 120 seconds to 600 seconds. Otherwise, the connection could be timeout since compiling time increases with the growth of model size.
>
> This is processor cores binding operation regarding the `device_num` and total processor numbers. If you are not expect to do it, remove the operations `taskset` in `scripts/run_distribute_train.sh`
>
> The `pretrained_path` should be a checkpoint of vgg16 trained on Imagenet2012. The name of weight in dict should be totally the same, also the batch_norm should be enabled in the trainig of vgg16, otherwise fails in further steps.
### Launch

```bash
# training example
  shell:
    Ascend:
      # distribute training example(8p)
      sh run_distribute_train.sh [DATASET_PATH] [PRETRAINED_BACKBONE] [RANK_TABLE_FILE]
      # standalone training
      sh run_standalone_train_ascend.sh [DATASET_PATH] [PRETRAINED_BACKBONE] [DEVICE_ID]
```

### Result

Training result will be stored in the example path. Checkpoints will be stored at `ckpt_path` by default, and training log  will be redirected to `./log`

```python
(8p)
...
epoch time: 3791.390 ms, per step time: 252.759 ms
epoch: 52 step: 15, loss is 0.6362047
epoch time: 4592.921 ms, per step time: 306.195 ms
epoch: 53 step: 15, loss is 0.9290344
epoch time: 7668.471 ms, per step time: 511.231 ms
epoch: 54 step: 15, loss is 0.6924481
epoch time: 4615.150 ms, per step time: 307.677 ms
epoch: 55 step: 15, loss is 0.72646177
epoch time: 5169.914 ms, per step time: 344.661 ms
epoch: 56 step: 15, loss is 0.68943715
epoch time: 6224.982 ms, per step time: 414.999 ms
epoch: 57 step: 15, loss is 0.66350377
epoch time: 2029.661 ms, per step time: 135.311 ms
epoch: 58 step: 15, loss is 1.0861614
epoch time: 5042.022 ms, per step time: 336.135 ms
epoch: 59 step: 15, loss is 0.7805732
epoch time: 4048.837 ms, per step time: 269.922 ms
epoch: 60 step: 15, loss is 0.92164075
epoch time: 4668.569 ms, per step time: 311.238 ms
epoch: 61 step: 15, loss is 0.61707103
epoch time: 4635.309 ms, per step time: 309.021 ms
epoch: 62 step: 15, loss is 0.75066316
epoch time: 3866.902 ms, per step time: 257.793 ms
epoch: 63 step: 15, loss is 0.45283592
epoch time: 5908.039 ms, per step time: 393.869 ms
epoch: 64 step: 15, loss is 0.6743599
epoch time: 3724.693 ms, per step time: 248.313 ms
epoch: 65 step: 15, loss is 0.69523007
epoch time: 4198.545 ms, per step time: 279.903 ms
epoch: 66 step: 15, loss is 0.7987636
epoch time: 3762.129 ms, per step time: 250.809 ms
...
(1p)
...
epoch time: 21513.703 ms, per step time: 172.110 ms
epoch: 509 step: 125, loss is 0.3683717
epoch time: 22848.661 ms, per step time: 182.789 ms
epoch: 510 step: 125, loss is 0.24322687
epoch time: 22933.186 ms, per step time: 183.465 ms
epoch: 511 step: 125, loss is 0.34699953
epoch time: 22799.518 ms, per step time: 182.396 ms
epoch: 512 step: 125, loss is 0.33718127
epoch time: 20791.753 ms, per step time: 166.334 ms
epoch: 513 step: 125, loss is 0.24444021
epoch time: 20732.120 ms, per step time: 165.857 ms
epoch: 514 step: 125, loss is 0.20801063
epoch time: 21774.794 ms, per step time: 174.198 ms
epoch: 515 step: 125, loss is 0.380308
epoch time: 19879.881 ms, per step time: 159.039 ms
epoch: 516 step: 125, loss is 0.23215821
epoch time: 20620.835 ms, per step time: 164.967 ms
epoch: 517 step: 125, loss is 0.2772872
epoch time: 20527.809 ms, per step time: 164.222 ms
epoch: 518 step: 125, loss is 0.31098235
epoch time: 20541.120 ms, per step time: 164.329 ms
epoch: 519 step: 125, loss is 0.42856824
epoch time: 21660.491 ms, per step time: 173.284 ms
epoch: 520 step: 125, loss is 0.2367183
...
```

## [Eval process](#contents)

### Usage

You can start training using python or shell scripts. The usage of shell scripts as follows:

- Ascend:

```bash
  sh run_eval_ascend.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]
```

### Launch

- A fast Locality-Aware NMS in C++ provided by the paper's author.(g++/gcc version 6.0 + will be ok),  you can click [here](https://github.com/argman/EAST) get it.
- You can download [evaluation tool](https://rrc.cvc.uab.es/?ch=4&com=mymethods&task=1) before evaluate . rename the tool as **evaluate** and make directory like following:

  ```shell
   ├─lnms                               # lnms tool
      ├─evaluate
      └─gt.zip                          # test ground Truth  
      └─rrc_evaluation_funcs_1_1.py     # evaluate Tool from icdar2015
      └─script.py                       # evaluate Tool from icdar2015  
    ├─eval.py                           # eval net
  ```

- The evaluation scripts are from [ICDAR Offline evaluation](http://rrc.cvc.uab.es/?ch=4&com=mymethods&task=1) and have been modified to run successfully with Python 3.7.1.
- Change the `evaluate/gt.zip` if you test on other datasets.
- Modify the parameters in `eval.py` and run:

```bash
# eval example
  shell:
      Ascend:
            sh run_eval_ascend.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]
```

> checkpoint can be produced in training process.

### Result

Evaluation result will be stored in the example path, you can find result like the followings in `log`.

```python
Calculated!{"precision": 0.8558974358974359, "recall": 0.803562831006259, "hmean": 0.828904891979141, "AP": 0}
```

# [Model description](#contents)

## [Performance](#contents)

### Training Performance

| Parameters          | Ascend                                                       |
| ------------------- | ------------------------------------------------------------ |
| Model Version       | EAST                                                         |
| Resource            | Ascend 910, cpu:2.60GHz 192cores, memory:755G                |
| uploaded Date       | 04/27/2021                                                   |
| MindSpore Version   | 1.1.1                                                        |
| Dataset             | 1000 images                                                  |
| Batch_size          | 8                                                            |
| Training Parameters | epoch=600, batch_size=8, lr=0.001                            |
| Optimizer           | Adam                                                         |
| Loss Function       | Dice for classification, Iou for bbox regression             |
| Loss                | ~0.27                                                        |
| Total time (8p)     | 1h10m                                                        |
| Scripts             | [east script](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/official/cv/east) |

#### Inference Performance

| Parameters          | Ascend                 |
| ------------------- | --------------------------- |
| Model Version       | EAST              |
| Resource            | Ascend 910, cpu:2.60GHz 192cores, memory:755G         |
| Uploaded Date       | 04/27/2021                |
| MindSpore Version   | 1.1.1              |
| Dataset             | 500 images               |
| Batch_size          | 1                         |
| Accuracy            | precision: 0.8558, recall: 0.80359, hmean: 0.8289 |
| Total time          | 2 min                      |
| Model for inference | 276M (.ckpt file) |

#### Training performance results

| **Ascend** | train performance |
| :--------: | :---------------: |
|     1p     |    40 img/s    |

| **Ascend** | train performance |
| :--------: | :---------------: |
|     8p     |     183 img/s     |

# [Description of Random Situation](#contents)

We set seed to 1 in train.py.

# [ModelZoo Homepage](#contents)

Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).

