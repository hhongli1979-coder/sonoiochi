# Contents

- [VGG Description](#vgg-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Features](#features)
    - [Mixed Precision](#mixed-precision)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Script Parameters](#script-parameters)
    - [Parameter configuration](#parameter-configuration)
    - [Training Process](#training-process)
        - [Training](#training)
    - [Evaluation Process](#evaluation-process)
        - [Evaluation](#evaluation)
- [Model Description](#model-description)
    - [Performance](#performance)
        - [Training Performance](#training-performance)
        - [Evaluation Performance](#evaluation-performance)
- [Description of Random Situation](#description-of-random-situation)
- [ModelZoo Homepage](#modelzoo-homepage)

# [VGG Description](#contents)

VGG, a very deep convolutional networks for large-scale image recognition, was proposed in 2014 and won the 1th place in object localization and 2th place in image classification task in ImageNet Large-Scale Visual Recognition Challenge 2014 (ILSVRC14).

[Paper](): Simonyan K, zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition[J]. arXiv preprint arXiv:1409.1556, 2014.

# [Model Architecture](#contents)

VGG 19 network is mainly consisted by several basic modules (including convolution and pooling layer) and three continuous Dense layer.
here basic modules mainly include basic operation like:  **3×3 conv** and **2×2 max pooling**.

# [Dataset](#contents)

Note that you can run the scripts based on the dataset mentioned in original paper or widely used in relevant domain/network architecture. In the following sections, we will introduce how to run the scripts using the related dataset below.

## Dataset used: [ImageNet2012](http://www.image-net.org/)

- Dataset size: ~146G, 1.28 million colorful images in 1000 classes
    - Train: 140G, 1,281,167 images
    - Test: 6.4G, 50, 000 images
 - Data format: RGB images
    - Note: Data will be processed in src/dataset.py

## Dataset organize way

  ImageNet2012

  > Unzip the ImageNet2012 dataset to any path you want and the folder should include train and eval dataset as follows:
  >
  > ```shell
  > └─dataset
  >   ├─ilsvrc                # train dataset
  >   └─validation_preprocess # evaluate dataset
  >```

# [Features](#contents)

## Mixed Precision

The [mixed precision](https://www.mindspore.cn/tutorial/training/en/master/advanced_use/enable_mixed_precision.html) training method accelerates the deep learning neural network training process by using both the single-precision and half-precision data formats, and maintains the network precision achieved by the single-precision training at the same time. Mixed precision training can accelerate the computation process, reduce memory usage, and enable a larger model or batch size to be trained on specific hardware.

For FP16 operators, if the input data type is FP32, the backend of MindSpore will automatically handle it with reduced precision. Users could check the reduced-precision operators by enabling INFO log and then searching ‘reduce precision’.

# [Environment Requirements](#contents)

- Hardware（GPU）
    - Prepare hardware environment with GPU processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below:
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Quick Start](#contents)

After installing MindSpore via the official website, you can start training and evaluation as follows:

- Running on GPU

```python
# run training example

python train.py --device_target="GPU" --data_path=[DATA_PATH] > output.train.log 2>&1 &

# run distributed training example

sh run_distribute_train_gpu.sh [DATA_PATH]

# run evaluation example

python eval.py --device_target="GPU" --data_path=[DATA_PATH]  --pre_trained=[PRE_TRAINED] > output.eval.log 2>&1 &
```

# [Script Description](#contents)

## [Script and Sample Code](#contents)

```shell
├── model_zoo
    ├── README.md                                 // descriptions about all the models
    ├── vgg19
        ├── README.md                             // descriptions about vgg
        ├── scripts
        │   ├── run_distribute_train_gpu.sh       // shell script for distributed training on GPU
        │   ├── run_standalone_train_gpu.sh       // shell script for single training on GPU
        │   ├── run_eval_gpu.sh                   // shell script for evaluation on GPU
        ├── src
        │   ├── utils
        │   │   ├── logging.py                    // logging format setting
        │   │   ├── sampler.py                    // create sampler for dataset
        │   │   ├── util.py                       // util function
        │   │   ├── var_init.py                   // network parameter init method
        │   ├── config.py                         // parameter configuration
        │   ├── crossentropy.py                   // loss calculation
        │   ├── dataset.py                        // creating dataset
        │   ├── linear_warmup.py                  // linear leanring rate
        │   ├── warmup_cosine_annealing_lr.py     // consine anealing learning rate
        │   ├── warmup_step_lr.py                 // step or multi step learning rate
        │   ├──vgg.py                             // vgg architecture
        ├── train.py                              // training script
        ├── eval.py                               // evaluation script
```

## [Script Parameters](#contents)

### Training

```python
usage: train.py [--device_target TARGET][--data_path DATA_PATH]
                [--is_distributed VALUE][--device_id DEVICE_ID]
                [--pre_trained PRE_TRAINED][--ckpt_path CHECKPOINT_PATH]
                [--ckpt_interval INTERVAL_STEP]

parameters/options:
  --device_target       the training backend type, Ascend or GPU, default is GPU.
  --is_distributed      the  way of traing, whether do distribute traing, value can be 0 or 1.
  --data_path           the storage path of dataset
  --device_id           the device which used to train model.
  --pre_trained         the pretrained checkpoint file path.
  --ckpt_path           the path to save checkpoint.
  --ckpt_interval       the epoch interval for saving checkpoint.

```

### Evaluation

```python
usage: eval.py [--device_target TARGET][--data_path DATA_PATH]
               [--pre_trained PRE_TRAINED][--device_id DEVICE_ID]

parameters/options:
  --device_target       the evaluation backend type, Ascend or GPU, default is GPU.
  --data_path           the storage path of dataset.
  --device_id           the device which used to evaluate model.
  --pre_trained         the checkpoint file path used to evaluate model.
```

## [Parameter configuration](#contents)

Parameters for both training and evaluation can be set in config.py.

- config for vgg19, ImageNet2012 dataset

```shell
"num_classes": 1000,                 # dataset class num
"lr": 0.04,                          # learning rate
"lr_init": 0.01,                     # initial learning rate
"lr_max": 0.1,                       # max learning rate
"lr_epochs": '30,60,90,120',         # lr changing based epochs
"lr_scheduler": "cosine_annealing",  # learning rate mode
"warmup_epochs": 0,                  # number of warmup epoch
"batch_size": 64,                    # batch size of input tensor
"max_epoch": 90,                    # only valid for taining, which is always 1 for inference
"momentum": 0.9,                     # momentum
"weight_decay": 1e-4,                # weight decay
"loss_scale": 1024,                  # loss scale
"label_smooth": 1,                   # label smooth
"label_smooth_factor": 0.1,          # label smooth factor
"buffer_size": 10,                   # shuffle buffer size
"image_size": '224,224',             # image size
"pad_mode": 'pad',                   # pad mode for conv2d
"padding": 1,                        # padding value for conv2d
"has_bias": True,                    # whether has bias in conv2d
"batch_norm": False,                 # whether has batch_norm in conv2d
"keep_checkpoint_max": 10,           # only keep the last keep_checkpoint_max checkpoint
"initialize_mode": "KaimingNormal",  # conv2d init mode
"has_dropout": True                  # whether using Dropout layer
```

## [Training Process](#contents)

### Training

#### Run vgg16 on GPU

- Training using single device(1p)

```python
python train.py  --device_target="GPU" --is_distributed=0 --data_path=$DATA_PATH  > output.train.log 2>&1 &
```

- Distributed Training

```bash
# distributed training(8p)
bash scripts/run_distribute_train_gpu.sh /path/ImageNet2012/train"
```

## [Evaluation Process](#contents)

### Evaluation

- Do eval as follows

```python
python eval.py --data_path=your_data_path --device_target="GPU" --pre_trained=./*-150-5004.ckpt > output.eval.log 2>&1 &
```

- The above python command will run in the background, you can view the results through the file `output.eval.log`. You will get the accuracy as following:

```shell
after allreduce eval: top1_correct=36636, tot=50000, acc=73.27%
after allreduce eval: top5_correct=45582, tot=50000, acc=91.16%
```

# [Model Description](#contents)

## [Performance](#contents)

### Training Performance

| Parameters                 | VGG19(GPU)                                       |
| -------------------------- |------------------------------------------------- |
| Model Version              | VGG19                                            |
| Resource                   | NV PCIE V100-16G                                 |
| uploaded Date              | 03/25/2021                                       |
| MindSpore Version          | 1.2.0                                            |
| Dataset                    | ImageNet2012                                     |
| Training Parameters        | epoch=90, batch_size=63, lr=0.04                 |
| Optimizer                  | Momentum                                         |
| Loss Function              | SoftmaxCrossEntropy                              |
| outputs                    | probability                                      |
| Loss                       | 1.5~2.0                                          |
| Checkpoint for Fine tuning | 1.1G(.ckpt file)                                 |
| Scripts                    |[vgg19](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/official/cv/vgg19) |

### Evaluation Performance

| Parameters          | VGG19(GPU)                  |
| ------------------- | --------------------------- |
| Model Version       | VGG19                       |
| Resource            | GPU                         |
| Uploaded Date       | 03/25/2021                  |
| MindSpore Version   | 1.2.0                       |
| Dataset             | ImageNet2012, 5000 images   |
| batch_size          | 64                          |
| outputs             | probability                 |
| Accuracy            | 1pc: 74.35%;                 |

# [Description of Random Situation](#contents)

In dataset.py, we set the seed inside “create_dataset" function. We also use random seed in train.py.

# [ModelZoo Homepage](#contents)  

Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).  
