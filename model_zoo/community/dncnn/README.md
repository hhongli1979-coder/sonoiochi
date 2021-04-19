<div align=center>
<img src="teaser.png"/>
<b>image raw| noisy image | denoised image</b></div>
</div>

# Contents

- [DnCNN Description](#dncnn-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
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

# [DnCNN Description](#contents)

Dncnn is a work on image denoising published in TIP in 2017. Its main contributions include two points: first, using the idea of residual learning, network learning is image noise rather than denoised image, which makes model learning easier; second, adding batch normalization layer to the model.

[Paper](https://arxiv.org/pdf/1608.03981.pdf)

# [Model Architecture](#contents)

There are two types of network structure which consist of 17 (Dncnn-S) and 20 (Dncnn-B) conv-bn-relu block, respectively.

# [Dataset](#contents)

## Dataset used

- Train: Set400

- Test: BSD68 and Set12

# [Environment Requirements](#contents)

- Hardware(GPU)
    - Prepare hardware environment with GPU processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Quick Start](#contents)

After installing MindSpore via the official website, you can start training and evaluation as follows:

# run training example

```python
python train.py --train_data=[DATA_PATH] > output.train.log 2>&1 &
```

# run distributed training example

```bash
sh scripts/run_distribute_train_gpu.sh [DATA_PATH]
```

# run evaluation example

```python
python eval.py --test_data_path=[DATA_PATH] --ckpt_path=[PRE_TRAINED] > output.eval.log 2>&1 &
```

```bash
sh scripts/run_standalone_eval_gpu.sh [DATA_PATH] [CKPT_PATH]
```

# [Script Description](#contents)

## [Script and Sample Code](#contents)

```shell
├── model_zoo
    ├── README.md                                 // descriptions about all the models
    ├── dncnn
        ├── README.md                             // descriptions about googlenet
        ├── scripts
        │   ├── run_distribute_train_gpu.sh       // shell script for distributed training on GPU
        │   ├── run_standalone_train_gpu.sh       // shell script for standalone training on GPU
        |   ├── run_standalone_eval_gpu.sh            // shell script for model evaluation on GPU
        ├── src
        │   ├── utils.py                          // helper definition
        │   ├── config.py                         // parameter configuration
        │   ├── loss.py                           // loss calculation
        │   ├── dataset.py                        // creating dataset
        │   ├── networks.py                       // model architecture
        ├── train.py                              // training script
        ├── eval.py                               // evaluation script
```

## [Script Parameters](#contents)

### Training

```shell
usage: train.py [--train_data DATA_PATH]
```

### Evaluation

```shell
usage: eval.py [--test_data_path DATA_PATH][--ckpt_path PRE_TRAINED]
```

## [Parameter configuration](#contents)

Parameters for both training and evaluation can be set in config.py.

```python
"lr": 0.001,                           # learning rate
"batch_size": 128,                    # batch size of input tensor
"epoch": 180,                         # only valid for taining, which is always 1 for inference
"sigma: 25",                              # noise level
```

## [Training Process](#contents)

### Training

#### Run dncnn on GPU

- Distributed Training

```bash
# distributed training(4p)
bash scripts/run_distribute_train_gpu.sh [DATA_PATH]
```

## [Evaluation Process](#contents)

### Evaluation

```python
python eval.py --test_data_path=your_data_path --ckpt_path=./*-70-781.ckpt > output.eval.log 2>&1 &
```

```bash
sh scripts/run_standalone_eval_gpu.sh [DATA_PATH] [CKPT_PATH]
```

# [Model Description](#contents)

## [Performance](#contents)

### Training Performance

| Parameters                 | DnCNN(GPU)                                      |
| -------------------------- |-------------------------------------------------|
| Model Version              | DnCNN-S                                         |
| Resource                   |NV SMX2 V100-32G                                 |
| uploaded Date              | 4/19/2021                                       |
| MindSpore Version          | 1.0.1                                           |
| Dataset                    |      Set400                                     |
| Training Parameters        |epoch=180, steps=335160, batch_size = 128, lr=0.001|
| Optimizer                  |Adam                                             |
| Loss Function              |AVERAGE MSE                                      |
| outputs                    |noise                                            |
| Loss                       |1.2~1.4                                          |
| Speed                      |4pcs 46.5ms/step                                 |
| Total time                 |4pcs: 4.3 hours                                  |
| Checkpoint for Fine tuning |7.66M(.ckpt file)                                |

### Evaluation Performance

| Parameters          | DnCNN(GPU)                     |
| ------------------- |---------------------           |
| Model Version       |    DnCNN-S                     |
| Resource            |   GPU                          |
| Uploaded Date       | 4/19/2021                      |
| MindSpore Version   | 1.0.1                          |
| Dataset             | BSD68, Set12                   |
| batch_size          |    1                           |
| outputs             |    noise                       |
| PSNR                |      Set12: 30.22 BSD68: 29.08 |

# [Description of Random Situation](#contents)

In dataset.py, we set the seed inside "create_dataset" function. We also use random seed in train.py.

# [ModelZoo Homepage](#contents)

 Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).  
