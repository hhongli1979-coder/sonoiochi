# Contents

- [ISyNet Description](#isynet-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
        - [Training Process](#training-process)
        - [Evaluation Process](#evaluation-process)
- [Model Description](#model-description)
    - [Performance](#performance)
        - [Evaluation Performance](#evaluation-performance)
- [Description of Random Situation](#description-of-random-situation)
- [ModelZoo Homepage](#modelzoo-homepage)

# [ISyNet Description](#contents)

ISyNets is a set of architectures designed to be fast on the Ascend 310 hardware and accurate at the same time. We show the advantage of the designed architectures for the NPU devices on ImageNet and the generalization ability for the downstream classification and detection tasks.

[Paper](TBD): Alexey Letunovskiy, Vladimir Korviakov, Vladimir Polovnikov, Anastasiia Kargapoltseva, Ivan Mazurenko, Yepan Xiong. ISyNet: Convolutional Neural Networksdesign for AI accelerator.

# [Model architecture](#contents)

The overall network architecture of ISyNet is show below:

[Link](https://arxiv.org/abs/2109.01932)

# [Dataset](#contents)

Dataset used: [ImageNet 2012](http://image-net.org/challenges/LSVRC/2012/)

- Dataset size:
    - Train: 1.2 million images in 1,000 classes
    - Test: 50,000 validation images in 1,000 classes
- Data format: RGB images.
    - Note: Data will be processed in src/dataset/dataset.py

# [Environment Requirements](#contents)

- Hardware (GPU)
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below:
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Script Description](#contents)

## [Script and Sample Code](#contents)

```markdown
├── README.md               # descriptions about ISyNet
├── script
│   ├── eval.sh             # evaluation script
│   ├── train_1p_gpu.sh     # training script on single GPU
│   └── train_distributed_gpu.sh    # distributed training script on multiple GPUs
├── ISyNet
│   ├── model.py            # Architecture Cell constructor
│   ├── backbone.py         # CNN Backbone constructor
│   ├── head.py             # Classification head constructor
│   ├── layers.py           # Definition of model's layers
│   └── json_parser_backbone.py     # Parser of architecture's JSON files
├── src
│   ├── callback.py         # loss, ema, and checkpoint callbacks
│   ├── dataset.py          # data preprocessing
│   ├── loss.py             # label-smoothing cross-entropy loss function
│   └── utils.py            # utility functions
├── eval.py                 # evaluation interface
└── trainIsyNet.py          # training interface
```

### [Training process](#contents)

#### Launch

```bash
# training on single GPU
  sh train_1p_gpu.sh
# training on multiple GPUs, the number after -n indicates how many GPUs will be used for training
  sh train_distributed_gpu.sh -n 8
```

Inside train.sh, there are hyperparameters that can be adjusted during training, for example:

```python
--drop 0.2                      dropout rate
--drop-connect 0                drop connect rate
--num-classes 1000              number of classes for training
--opt-eps 0.001                 optimizer's epsilon
--lr 0.048                      learning rate
--batch-size 128                batch size
--decay-epochs 2.4              learning rate decays every 2.4 epoch
--warmup-lr 1e-6                warm up learning rate
--warmup-epochs 3               learning rate warm up epoch
--decay-rate 0.97               learning rate decay rate
--ema-decay 0.9999              decay factor for model weights moving average
--weight-decay 1e-5             optimizer's weight decay
--epochs 450                    number of epochs to be trained
--ckpt_save_epoch 1             checkpoint saving interval
--workers 8                     number of processes for loading data
--amp_level O0                  training auto-mixed precision
--opt rmsprop                   optimizers, currently we support SGD and RMSProp
--data_path /path_to_ImageNet/
--GPU                           using GPU for training
--dataset_sink                  using sink mode
--jsonFile /path/to/architecture/definition/file.json
--weight_standardization 1      using weight standardization
--lastBN 1                      using batchnorm before softmax
```

The config above was used to train ISyNets on ImageNet

> checkpoints will be saved in the ./device_{rank_id} folder (single GPU)
or ./device_parallel folder (multiple GPUs)

### [Evaluation Process](#contents)

#### Launch

```bash
# infer example

sh eval.sh
```

Inside the eval.sh, there are configs that can be adjusted during inference, for example:

```python
--num-classes 1000
--batch-size 128
--workers 8
--data_path /path_to_ImageNet/
--GPU
--ckpt /path/to/pretrained/checkpoint.ckpt
--jsonFile /path/to/architecture/definition/file.json
--weight_standardization 1
--lastBN 1
--dataset_sink > isynet_c_eval.log 2>&1 &
```

> checkpoint can be produced in training process.

# [Model Description](#contents)

## [Performance](#contents)

### Evaluation Performance

| Model               | ImageNet Top-1 | Latency, ms* | Params, x10^6 | MACs, x10^9 |
| ------------------- | -------------- | ------------ | ------------- | ----------- |
| ISyNet-N0           | 75.44          | 0.36         | 9.59          | 1.13        |
| ResNet-18+          | 75.00          | 0.638        | 11.69         | 2.28        |
| ISyNet-N1           | 76.84          | 0.66         | 7.42          | 2.85        |
| ISyNet-N1-S1        | 77.30          | 0.68         | 7.82          | 2.88        |
| ISyNet-N1-S2        | 77.85          | 0.75         | 8.86          | 3.34        |
| ISyNet-N1-S3        | 78.55          | 0.90         | 10.81         | 4.12        |
| ResNet-34+          | 78.44          | 1.03         | 21.8          | 4.63        |
| ISyNet-N2           | 79.37          | 1.05         | 19.43         | 4.93        |
| ISyNet-N3           | 80.16          | 1.50         | 20.47         | 7.32        |
| ResNet-50+          | 80.52          | 1.71         | 25.56         | 5.19        |

*Latency is measured on Ascend 310 NPU accelerator with batch size 32.

*More details in [Paper](https://arxiv.org/abs/2109.01932).

# [Description of Random Situation](#contents)

We set the seed inside dataset.py. We also use random seed in trainIsyNet.py.

# [ModelZoo Homepage](#contents)

Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).
