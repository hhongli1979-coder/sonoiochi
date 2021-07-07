# FastText

<!-- TOC -->

- [FastText](#fasttext)
- [Model Structure](#model-structure)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)
- [Script Description](#script-description)
    - [Dataset Preparation](#dataset-preparation)
    - [Configuration File](#configuration-file)
    - [Training Process](#training-process)
    - [Inference Process](#inference-process)
- [Model Description](#model-description)
    - [Performance](#performance)
        - [Training Performance](#training-performance)
        - [Inference Performance](#inference-performance)
- [Random Situation Description](#random-situation-description)
- [Others](#others)
- [ModelZoo HomePage](#modelzoo-homepage)

<!-- /TOC -->

## [FastText](#contents)

FastText is a fast text classification algorithm, which is simple and efficient. It was proposed by Armand
Joulin, Tomas Mikolov etc. in the article "Bag of Tricks for Efficient Text Classification" in 2016. It is similar to
CBOW in model architecture, where the middle word is replace by a label. FastText adopts ngram feature as addition feature
to get some information about words. It speeds up training and testing while maintaining high precision, and widly used
in various tasks of text classification.

[Paper](https://arxiv.org/pdf/1607.01759.pdf): "Bag of Tricks for Efficient Text Classification", 2016, A. Joulin, E. Grave, P. Bojanowski, and T. Mikolov

## [Model Structure](#contents)

The FastText model mainly consists of an input layer, hidden layer and output layer, where the input is a sequence of words (text or sentence).
The output layer is probability that the words sequence belongs to different categories. The hidden layer is formed by average of multiple word vector.
The feature is mapped to the hidden layer through linear transformation, and then mapped to the label from the hidden layer.

## [Dataset](#contents)

Note that you can run the scripts based on the dataset mentioned in original paper or widely used in relevant domain/network
architecture. In the following sections, we will introduce how to run the scripts using the related dataset below.

- AG's news topic classification dataset
- DBPedia Ontology Classification Dataset
- Yelp Review Polarity Dataset

## [Environment Requirements](#content)

- Framework
    - [MindSpore](https://gitee.com/mindspore/mindspore)
- For more information, please check the resources below:
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

## [Quick Start](#content)

After dataset preparation, you can start training and evaluation as follows:

- Running on GPU

    ```bash
    # run training example
    cd ./scripts
    sh run_standalone_train_gpu.sh [TRAIN_DATASET]

    # run distributed training example
    sh run_distributed_train_8p_gpu.sh [TRAIN_DATASET]

    # run evaluation example
    sh run_eval_gpu.sh [DATASET_PATH] [DATASET_NAME] [MODEL_CKPT]
    ```

## [Script Description](#content)

The FastText network script and code result are as follows:

```text
├── fasttext
  ├── README.md                              // Introduction of FastText model.
  ├── README-CN.md                           // Introduction of FastText model in Chinese
  ├── src
  │   ├──create_dataset.py                   // Dataset preparation.
  │   ├──fasttext_model.py                   // FastText model architecture.
  │   ├──fasttext_train.py                   // Use FastText model architecture.
  │   ├──load_dataset.py                     // Dataset loader to feed into model.
  │   ├──lr_scheduler.py                     // Learning rate scheduler.
  ├── scripts
  │   ├──run_distributed_train_8p_GPU.sh     // shell script for distributed train on GPU.
  │   ├──run_eval_gpu.sh                     // shell script for standalone eval on GPU.
  │   ├──run_standalone_train_gpu_GPU.sh     // shell script for standalone train on GPU.
  ├── export.py                              // Export API entry.
  ├── eval.py                                // Infer API entry.
  ├── train.py                               // Train API entry.
```

### [Dataset Preparation](#content)

- Download the AG's News Topic Classification Dataset, DBPedia Ontology Classification Dataset and Yelp Review Polarity Dataset. Unzip datasets to any path you want.

- Run the following scripts to do data preprocess and convert the original data to mindrecord for training and evaluation.

    ``` bash
    cd scripts
    sh creat_dataset.sh [SOURCE_DATASET_PATH] [DATASET_NAME]
    ```

### [Configuration File](#content)

Parameters for both training and evaluation can be set in config.py. All the datasets are using same parameter name, parameters value could be changed according the needs.

- Network Parameters

    ```text
      vocab_size               # vocabulary size.
      buckets                  # bucket sequence length.
      test_buckets             # test dataset bucket sequence length.
      batch_size               # batch size of input dataset.
      embedding_dims           # The size of each embedding vector.
      num_class                # number of labels.
      epoch                    # total training epochs.
      lr                       # initial learning rate.
      min_lr                   # minimum learning rate.
      warmup_steps             # warm up steps.
      poly_lr_scheduler_power  # a value used to calculate decayed learning rate.
      pretrain_ckpt_dir        # pretrain checkpoint direction.
      keep_ckpt_max            # Max ckpt files number.
    ```

### [Training Process](#content)

- Running on GPU

    - Start task training on a single device

        ```bash
        train.py [--data_path DATASET] [--data_name DATANAME][--is_distributed 0]
        ```

    - run the shell script

        ```bash
        cd ./scripts
        sh run_standalone_train_gpu.sh [TRAIN_DATASET]
        ```

    - Task training on multiple device:

        ```bash
         mpirun -n 8 --allow-run-as-root python train.py [--data_path DATASET] [--data_name DATANAME][--is_distributed 1]
        ```

    - Running scripts for distributed training of FastText, run the following command in bash to be executed in `scripts/`

        ```bash
        cd ./scripts
        sh run_distributed_train_8p_gpu.sh [TRAIN_DATASET]
        ```

### [Inference Process](#content)

- Running on GPU

    - Running eval.py

        ```bash
        eval.py [--data_path DATASET][ --data_name DATANAME][--model_ckpt MODEL_CKPT]
        ```       

    - Running scripts for evaluation of FastText. The commdan as below.

        ```bash
        cd ./scripts
        sh run_eval_gpu.sh [DATASET_PATH] [DATASET_NAME] [MODEL_CKPT]
        ```

## [Model Description](#content)

### [Performance](#content)

#### Training Performance

| Parameters               | Ascend                                                       | GPU                                                    |
| ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Resource                 | Ascend 910; OS Euler2.8                                      | A+K                                             |
| uploaded Date            | 11/21/2020 (month/day/year)                                  | 6/30/2021 (month/day/year)                                   |
| MindSpore Version        | 1.1.0                                                        | 1.0.1                                                         |
| Dataset                  | AG's News Topic Classification Dataset                       | AG's News Topic Classification Dataset                       |
| Training Parameters      | epoch=5, batch_size=512                                      | epoch=5, batch_size=512                                      |
| Optimizer                | Adam                                                         | Adam                                                         |
| Loss Function            | Softmax Cross Entropy                                        | Softmax Cross Entropy                                        |
| outputs                  | probability                                                  | probability                                                  |
| Speed                    | 10ms/step (1pcs)                                             | 8.556ms/step(1pcs)                                           |
| Epoch Time               | 2.36s (1pcs)                                                 | 2.02s(1pcs)                                                 |
| Loss                     | 0.0067                                                       | 0.0085                                                       |
| Params (M)               | 22                                                           | 22                                                           |
| Checkpoint for inference | 254M (.ckpt file)                                            | 254M (.ckpt file)                                            |

| Parameters               | Ascend                                                       | GPU                                                          |
| ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Resource                 | Ascend 910; OS Euler2.8                                      | A+K                                             |
| uploaded Date            | 11/21/2020 (month/day/year)                                  | 6/30/2021 (month/day/year)                                   |
| MindSpore Version        | 1.1.0                                                        | 1.0.1                                                         |
| Dataset                  | DBPedia Ontology Classification Dataset                      | DBPedia Ontology Classification Dataset                      |
| Training Parameters      | epoch=5, batch_size=4096                                     | epoch=5, batch_size=4096                                     |
| Optimizer                | Adam                                                         | Adam                                                         |
| Loss Function            | Softmax Cross Entropy                                        | Softmax Cross Entropy                                        |
| outputs                  | probability                                                  | probability                                                  |
| Speed                    | 58ms/step (1pcs)                                             | 41.17ms/step(1pcs)                                           |
| Epoch Time               | 8.15s (1pcs)                                                 | 3.96s(1pcs)                                                  |
| Loss                     | 2.6e-4                                                       | 0.0004                                                       |
| Params (M)               | 106                                                          | 106                                                          |
| Checkpoint for inference | 1.2G (.ckpt file)                                            | 1.2G (.ckpt file)                                            |

| Parameters               | Ascend                                                       | GPU                                                          |
| ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Resource                 | Ascend 910; OS Euler2.8                                      | A+K                                             |
| uploaded Date            | 11/21/2020 (month/day/year)                                  | 6/30/2021 (month/day/year)                                   |
| MindSpore Version        | 1.1.0                                                        | 1.0.1                                                       |
| Dataset                  | Yelp Review Polarity Dataset                                 | Yelp Review Polarity Dataset                                 |
| Training Parameters      | epoch=5, batch_size=2048                                     | epoch=5, batch_size=2048                                     |
| Optimizer                | Adam                                                         | Adam                                                         |
| Loss Function            | Softmax Cross Entropy                                        | Softmax Cross Entropy                                        |
| outputs                  | probability                                                  | probability                                                  |
| Speed                    | 101ms/step (1pcs)                                            | 35.14ms/step(1pcs)                                           |
| Epoch Time               | 28s (1pcs)                                                   | 7.68s(1pcs)                                                  |
| Loss                     | 0.062                                                        | 0.002                                                        |
| Params (M)               | 103                                                          | 103                                                          |
| Checkpoint for inference | 1.2G (.ckpt file)                                            | 1.2G (.ckpt file)                                            |

#### Inference Performance

| Parameters          | Ascend                      | GPU |
| ------------------- | --------------------------- | ------------------- |
| Resource            | Ascend 910; OS Euler2.8                 | A+K |
| Uploaded Date       | 12/21/2020 (month/day/year) | 6/30/2021 (month/day/year) |
| MindSpore Version   | 1.1.0                       | 1.0.1  |
| Dataset             | AG's News Topic Classification Dataset            | AG's News Topic Classification Dataset |
| batch_size          | 512                         | 128 |
| Epoch Time          | 2.36s                       | 2.815s(1pcs) |
| outputs             | label index                 | label index |
| Accuracy            | 92.53                        | 92.48 |
| Model for inference | 254M (.ckpt file)           | 254M (.ckpt file) |

| Parameters          | Ascend                      | GPU |
| ------------------- | --------------------------- | ------------------- |
| Resource            | Ascend 910; OS Euler2.8                | A+K |
| Uploaded Date       | 12/21/2020 (month/day/year) | 6/30/2021 (month/day/year) |
| MindSpore Version   | 1.1.0                       | 1.0.1  |
| Dataset             | DBPedia Ontology Classification Dataset            | DBPedia Ontology Classification Dataset |
| batch_size          | 4096                         | 4096 |
| Epoch Time          | 8.15s                          | 4.87s |
| outputs             | label index                 | label index |
| Accuracy            | 98.6                        | 98.61 |
| Model for inference | 1.2G (.ckpt file)           | 1.2G (.ckpt file) |

| Parameters          | Ascend                      | GPU |
| ------------------- | --------------------------- | ------------------- |
| Resource            | Ascend 910; OS Euler2.8                 | A+K |
| Uploaded Date       | 12/21/2020 (month/day/year) | 6/30/2021 (month/day/year) |
| MindSpore Version   | 1.1.0                       | 1.0.1 |
| Dataset             | Yelp Review Polarity Dataset            | Yelp Review Polarity Dataset |
| batch_size          | 2048                         | 2048 |
| Epoch Time          | 28s                         | 8.46s |
| outputs             | label index                 | label index |
| Accuracy            | 95.7                        | 95.89 |
| Model for inference | 1.2G (.ckpt file)           | 1.2G (.ckpt file) |

## [Random Situation Description](#content)

There only one random situation.

- Initialization of some model weights.

Some seeds have already been set in train.py to avoid the randomness of weight initialization.