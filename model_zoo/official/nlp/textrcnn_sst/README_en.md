# Contents

- [TextRCNN Description](#textrcnn-description)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Environment Requirements](#environment-requirements)
- [Quick Start](#quick-start)
- [Script Description](#script-description)
    - [Script and Sample Code](#script-and-sample-code)
    - [Script Parameters](#script-parameters)
    - [Training Process](#training-process)
        - [Training](#training)
        - [Distributed Training](#distributed-training)  
    - [Evaluation Process](#evaluation-process)
        - [Evaluation](#evaluation)
- [Model Description](#model-description)
    - [Performance](#performance)  
        - [Training Performance](#training-performance)
        - [Inference Performance](#inference-performance)
    - [How to use](#how-to-use)
        - [Training](#training)
- [Description of Random Situation](#description-of-random-situation)
- [ModelZoo Homepage](#modelzoo-homepage)

# [TextRCNN Description](#contents)

TextRCNN, a shallow recurrent convolutional neural network for text classification, was proposed in 2015. In this model, a recurrent structure is applied to capture contextual information when learning word representations, and a max-pooling layer is used to judge which words play key roles in text classification. Experiments were conducted on four commonly used datasets, and the results show that this model outperforms textcnn and other shallow networks on several datasets.

[Paper](http://www.nlpr.ia.ac.cn/cip/~liukang/liukangPageFile/Recurrent%20Convolutional%20Neural%20Networks%20for%20Text%20Classification.pdf):  Siwei Lai, Liheng Xu, Kang Liu, Jun Zhao. "Recurrent Convolutional Neural Networks for Text Classification." *Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence*. 2015.

# [Model Architecture](#contents)

Specifically, the TextRCNN uses the bidirectional RNN network to get left context and right context information of each word, and they are concatenated with the raw word embeddings for word representation. A max-pooling layer is then applied to automatically select important words. The original paper uses self pretrained word vectors of size 50, and we use glove word vectors of size 300 to get higher text classification accuracy.

# [Dataset](#contents)

Note that you can run the scripts based on the dataset mentioned in original paper or widely used in relevant domain/network architecture. In the following sections, we will introduce how to run the scripts using the related dataset below.

Dataset used: [SST-1](<https://nlp.stanford.edu/sentiment/code.html>)

- Dataset size：2.86M，11885 movie reviews in 5 sentiment classes: very negative, negative, neutral, positive, very positive
    - Train：2.05M，8544 reviews
    - Dev: 274K, 1101 reviews
    - Test：546K，2210 reviews
    - Note：Data will be processed in process_data.py, the original data from website is in tree table format

# [Environment Requirements](#contents)

- Hardware（GPU）
    - Prepare hardware environment with GPU processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below：
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

# [Quick Start](#contents)

After installing MindSpore via the official website, you can start training and evaluation as follows:

- running on GPU

  For running on GPU, please use  `GPU` as `device_target`  in configuration file src/config.py

  ```python
  # run training example
  python train.py > train.log 2>&1 &
  OR
  sh scripts/run_train_gpu.sh

  # run evaluation example
  python eval.py --ckpt_path=[CHECKPOINT_PATH]
  OR
  sh scripts/run_eval_gpu.sh [CHECKPOINT_PATH]
  ```

We use SST-1 dataset by default.

# [Script Description](#contents)

## [Script and Sample Code](#contents)

```bash
├── model_zoo
    ├── README.md                          // descriptions about all the models
    ├── textrcnn
        ├── README_cn.md                    // descriptions about textrcnn in Chinese
        ├── README_en.md                    // descriptions about textrcnn in English
        ├── scripts
        │   ├──run_train_gpu.sh         // shell script for training on GPU
        │   ├──run_eval_gpu.sh          // shell script for evaluation on GPU
        │   ├──run_download_process_data.sh          // download and process SST-1 dataset and glove.42B.300d word embeddings
        ├── src
        │   ├──dataset.py             // creating dataset
        │   ├──textrcnn.py          // textrcnn architecture
        │   ├──pooling.py          // add MaxPool1d operator
        │   ├──config.py            // parameter configuration
        ├── process_data.py     // change SST-1 dataset from tree format to text-label format, add "1917494 300\n" as first line to glove file to show vocab size and word vector size
        ├── train.py               // training script
        ├── eval.py               //  evaluation script

```

## [Script Parameters](#contents)

Parameters for both training and evaluation can be set in config.py

- config for TextRCNN, SST-1 dataset

  ```python
  'nump_classes': 5        # the number of classes in the dataset
  'lr_normal': 1.2e-3            # normal learning rate
  'batch_size': 64         # training batch size
  'epoch_size': 3         # total training epochs
  'weight_decay': 0      # weight decay value
  'warmup_range': 0 / 20    # portion to do warmup (linearly increase learning rate)
  'normalrun_range': 13 / 20    # portion to do normal run (constant learning rate)
  'shrink1_range': 0 / 20    # portion to do step 1 shrink (reduced constant learning rate)
  'shrink2_range': 7 / 20    # portion to do step 2 shrink (further reduced constant learning rate)
  'seq_length': 55    # input sequence length
  'wordvec_length': 300       # size of glove word vectors
  'rnn_hidden_size': 300        # size of hidden state in rnn network
  'text_hidden_size': 400    # size of dense layer after rnn network
  'drop_out': 0.5    # drop out(keep probability) rate of rnn network
  'num_layers': 1    # number of layers for rnn network
  'data_path': './data/SST/'  # path to the train and evaluation datasets
  'glove_path':'./data/glove.42B/glove.42B.300d.txt'    # path to the glove word embeddings
  'device_target': 'GPU' # device running the program
  'keep_checkpoint_max': 4 # only keep the last keep_checkpoint_max checkpoint
  ```

For more configuration details, please refer the script `config.py`.

## [Training Process](#contents)

### Training

- running on GPU

  run once

  ```bash
  python train.py > train.log 2>&1 &
  ```

  OR,

  ```bash
  sh scripts/run_train_gpu.sh
  ```

  The python command above will run in the background, you can view the results through the file train.log.

  After training, you'll get some checkpoint files under the folder `./models/` by default.

## [Evaluation Process](#contents)

### Evaluation

- evaluation on SST-1 dataset when running on GPU

  Before running the command below, please check the checkpoint path used for evaluation.

  ```bash
  python eval.py --ckpt_path=[CHECKPOINT_PATH]  > eval.log 2>&1 &
  ```

  OR,

  ```bash
  sh scripts/run_eval_gpu.sh [CHECKPOINT_PATH]
  ```

  The above python command will run in the background. You can view the results through the file "eval.log".
  --ckpt_path can be the directory of the folder that contains model checkpoints or a checkpoint file. When it's a folder, the script will automatically find the last checkpoint (sorted in alphabetic order) and evaluate it. The default ckpt_path is "./models".
  The accuracy of the test dataset will be as follows:

  ```python
  # grep "accuracy: " eval.log
  [INFO] accuracy:  0.49494485294117646
  ```

# [Model Description](#contents)

## [Performance](#contents)

### Evaluation Performance

#### TextRCNN on SST-1

| Parameters                 | GPU                    |
| -------------------------- | ---------------------- |
| Resource                   | NV SMX2 V100-32G       |
| MindSpore Version          | 1.0.0                  |
| Dataset                    | SST-1               |
| Training Parameters        | epoch=3, batch_size=64, lr_normal=1.2e-3, weight_decay=0    |
| Optimizer                  | Adam               |
| Loss Function              | Softmax Cross Entropy  |
| outputs                    | probability            |
| Loss                       | <1.0                |
| Speed                      | 1pc: 20.4 ms/step      |
| Total time                 | 1pc: 17s     |
| Checkpoint | 82.20M (.ckpt file)    |

### Inference Performance

#### TextRCNN on SST-1

| Parameters          | GPU                         |
| ------------------- | --------------------------- |
| Resource            | GPU                         |
| MindSpore Version   | 1.0.0                       |
| Dataset             | SST-1 11,855 movie reviews     |
| batch_size          | 64                         |
| outputs             | probability                 |
| Accuracy            | 1pc: 49.49%      |

## [How to use](#contents)

### Inference

If you need to use the trained model to perform inference on multiple hardware platforms, such as GPU, Ascend 910 or Ascend 310, you can refer to this [Link](https://www.mindspore.cn/tutorial/training/en/master/advanced_use/migrate_3rd_scripts.html). Following the steps below, this is a simple example:

- Running on GPU:

  ```python
  # Set context
  context.set_context(mode=context.GRAPH_HOME, device_target="GPU")

  # Load unseen dataset for inference
  dataset = mindspore.dataset.GeneratorDataset(source, column_names=["data", "label"], shuffle=True)

  # Define model
  net = TestRCNN(model_config)
  opt = nn.Adam(filter(lambda x: x.requires_grad, net.get_parameters()), learning_rate=learning_rate,
                 weight_decay=train_config.weight_decay)
  loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
  model = Model(net, loss_fn=loss, optimizer=opt, metrics={'acc': Accuracy()})


  # Make predictions on the unseen dataset
  acc = model.eval(dataset)
  print("accuracy: ", acc)

 ```

# [Description of Random Situation](#contents)

In train.py, we set seed to be 1(set_seed(1)), which means that each time you run the code, you'll get the same initialization state and  the same results. You can remove that if you want more randomness.

# [ModelZoo Homepage](#contents)

 Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).  
