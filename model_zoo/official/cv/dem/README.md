# Contents

- [DEM Description](#DEM-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Script Parameters](#script-parameters)
    - [Training Process](#training-process)
        - [Training](#training)  
    - [Evaluation Process](#evaluation-process)
        - [Evaluation](#evaluation)
- [Model Description](#model-description)
    - [Performance](#performance)  
        - [Evaluation Performance](#evaluation-performance)
- [ModelZoo Homepage](#modelzoo-homepage)

# [DEM Description](#contents)

Deep Embedding Model (DEM) proposes a new zero shot learning (ZSL) model, which maps the semantic space to the visual feature space. That‘s to say, DEM maps the low dimensional space to the high dimensional space, thus avoiding the hubness problem. And a multi-modal semantic feature fusion method is proposed, which is used for joint optimization in an end-to-end manner.

[Paper](https://arxiv.org/abs/1611.05088): Li Zhang, Tao Xiang, Shaogang Gong."Learning a Deep Embedding Model for Zero-Shot Learning" *Proceedings of the CVPR*.2017.

# [Model Architecture](#contents)

DEM uses googlenet to extract features, and then uses multimodal fusion method to train in attribute space, wordvector space and fusion space.

# [Dataset](#contents)

Dataset used: AwA, CUB. Download data from [here](https://www.robots.ox.ac.uk/~lz/DEM_cvpr2017/data.zip)

```bash
    - Note：Data will be processed in dataset.py
```

- The directory structure is as follows:

```bash
  └─data
      ├─AwA_data
      │     ├─attribute       #attribute data
      │     ├─wordvector      #wordvector data
      │     ├─test_googlenet_bn.mat
      │     ├─test_labels.mat
      │     ├─testclasses_id.mat
      │     └─train_googlenet_bn.mat
      └─CUB_data       #The directory is similar to AwA_ data
```

# [Environment Requirements](#contents)

- Hardware（Ascend/GPU/CPU）
    - Prepare hardware environment with Ascend, GPU, or CPU processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Quick Start](#contents)

After installing MindSpore via the official website, you can start training and evaluation as follows:

```python
# Place dataset in '/data/DEM_data', rename and unzip
mv data.zip DEM_data.zip
mv ./data.zip /data
cd /data
unzip DEM_data.zip

# Enter the script dir and start training
sh run_standalone_train_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
Example: sh run_standalone_train_ascend.sh 0 AwA fusion /data/DEM_data ../output

# Enter the script dir and start evaluating
sh run_standalone_eval_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
Example: sh run_standalone_eval_ascend.sh 0 AwA fusion /data/DEM_data ../output

#Note: Word and fusion training in CUB dataset are not supported
```

# [Script Description](#contents)

## [Script and Sample Code](#contents)

```bash
├── cv
    ├── DEM
        ├── README.md                    // descriptions about DEM
        ├── README_CN.md                 // descriptions about DEM in Chinese
        ├── requirements.txt             // package needed
        ├── scripts
        │   ├──run_standalone_train_cpu.sh             // train in cpu
        │   ├──run_standalone_train_gpu.sh             // train in gpu
        │   ├──run_standalone_train_ascend.sh          // train in ascend
        │   ├──run_standalone_eval_cpu.sh             //  evaluate in cpu  
        │   ├──run_standalone_eval_gpu.sh             //  evaluate in gpu
        │   └──run_standalone_eval_ascend.sh          //  Ascend评估
        ├── src
        │   ├──dataset.py           // load dataset
        │   ├──demnet.py            // DEM framework
        │   ├──config.py            // parameter configuration
        │   ├──kNN.py               // k-Nearest Neighbor
        │   ├──kNN_cosine.py        // k-Nearest Neighbor cosine
        │   ├──set_parser.py        // basic parameters
        │   └──utils.py             // functions used
        ├── train.py                // training script
        ├── eval.py                 // evaluation script
        └── export.py               // exportation script
```

## [Script Parameters](#contents)

```python
Major parameters in train.py and config.py as follows:

--device_target:Device target, choose from"Ascend", "GPU", "CPU"
--device_id:Device ID
--dataset:Dataset used, choose from "AwA", "CUB"
--train_mode:Train_mode, choose from "att"(attribute), "word"(wordvector), "fusion"
--batch_size:Training batch size.
--one_round_step:The number of steps between each calculation accuracy
--all_round_step:Total training steps
--data_path:Path where the dataset is saved
--ckpt_path_root:Path where the ckpt is saved
--file_format:Model transformation format

```

## [Training Process](#contents)

### Training

```bash
python train.py --data_path=/YourDataPath --ckpt_path_root=/YourCkptPath --dataset=[AwA|CUB] --train_mode=[att|word|fusion]
# or enter script dir, and run the script
sh run_standalone_train_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
```

After training, the loss value will be achieved as follows:

```bash
============== Starting Training ==============
step: 0 / 30000
loss: 0.6622952
total time: 86.05672907829285

step: 200 / 30000
loss: 0.33010426
total time: 97.42542839050293

step: 400 / 30000
loss: 0.313595
total time: 136.96047258377075

...

step: 3000 / 30000
loss: 0.24124229
total time: 296.3245439529419

step: 3200 / 30000
loss: 0.22076494
total time: 309.14029264450073

...
```

The model checkpoint will be saved in [CKPT_PATH_ROOT], which has been designated in the script.

## [Evaluation Process](#contents)

### Evaluation

Before running the command below, please check the checkpoint path used for evaluation.

```bash
python eval.py --data_path=/YourDataPath --ckpt_path_root=/YourCkptPath --dataset=[AwA|CUB] --train_mode=[att|word|fusion]
# or enter script dir, and run the script
sh run_standalone_eval_ascend.sh [DEVICE_ID] [AwA|CUB] [att|word|fusion] [DATA_PATH] [CKPT_PATH_ROOT]
```

The accuracy of the test dataset is as follows:

```bash
============== Starting Evaluating ==============
accuracy _ AwA _ att = 0.8433656957928802
accuracy _ AwA _ word = 0.7543689320388349
accuracy _ AwA _ fusion = 0.847411003236246
accuracy _ CUB _ att = 0.5884759631776338
```

# [Model Description](#contents)

## [Performance](#contents)

### Evaluation Performance

| Parameters            | DEM_AwA     | DEM_CUB    |
| ------------------ | -------------------|------------------ |
| Resource          | Ascend 910; CPU 2.60GHz, 192cores; Memory 755G;OS CentOS8.2             | Ascend 910; CPU 2.60GHz, 192cores; Memory 755G;OS CentOS8.2             |
| uploaded Date    | 04/26/2021 (month/day/year)        | 04/26/2021 (month/day/year)              |
| MindSpore Version    | 1.1.0         | 1.1.0                |
| Dataset      | AwA  | CUB   |
| Training Parameters   | steps=30000, batch_size = 64, lr=1e-5 / 1e-4 / 1e-4     |steps=30000, batch_size = 100, lr=1e-5   |
| Optimizer     | Adam        | Adam    |
| Loss Function   | MSELoss      | MSELoss   |
| outputs      | probability         | probability      |
| Training mode   | attribute, wordvector, fusion    | attribute   |
| Speed      | 61.4ms/step, 44.1ms/step, 114.5ms/step   |  82.5ms/step
| Total time    | 1949s / 1395s / 3571s    |  2582s
| Checkpoint for Fine tuning | 3040k / 4005k / 7426k (.ckpt file) | 3660k (.ckpt file)
| Accuracy calculation method   | kNN / kNN_cosine / kNN_cosine       | kNN      |

## [Description of Random Situation](#contents)

In dataset.py, we use "numpy.random.shuffle()" function to shuffle dataset.

## [ModelZoo Homepage](#contents)  

Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).  
