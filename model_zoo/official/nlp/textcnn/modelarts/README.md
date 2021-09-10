# ModelArts脚本

modelarts脚本运行于华为云modelarts一站式开发平台，提供TextCnn模型训练、模型评估和模型冻结等功能，代码目录结构如下：

```bash
modelarts
|-- eval_start.py               # 模型精度评估脚本
|-- export_start.py             # 模型冻结脚本
`-- train_start.py              # 模型训练脚本
```

借鉴gitee网站mindspore r1.3 版本modelzoo目录[textcnn](https://gitee.com/mindspore/mindspore/tree/r1.3/model_zoo/official/nlp/textcnn/)脚本参数引入方式，本项目脚本参数从根目录下 mr_config.yaml 文件读取。如需设定或更改脚本参数，请在脚本运行前修订mr_config.yaml相关字段。

mr_config.yaml 文件内容如下：

```yaml
# Builtin Configurations(DO NOT CHANGE THESE CONFIGURATIONS unless you know exactly what you are doing)
enable_modelarts: False
# Url for modelarts
data_url: ""
train_url: ""
checkpoint_url: ""
# Path for local
data_path: "/cache/data"
output_path: "/cache/train"
load_path: "/cache/checkpoint_path/"
device_target: 'Ascend'
enable_profiling: False

# ==============================================================================
# Training options
dataset: 'MR'
pre_trained: False
num_classes: 2
batch_size: 64
epoch_size: 4
weight_decay: 3e-5
keep_checkpoint_max: 1
checkpoint_path: "./checkpoint/"
checkpoint_file_path: "train_textcnn-4_149.ckpt"
word_len: 51
vec_length: 40
base_lr: 1e-3
label_dir: ""
result_dir: ""
result_path: "./preprocess_Result/"

# Export options
device_id: 0
file_name: "textcnn"
file_format: "AIR"

---
# Help description for each configuration
enable_modelarts: "Whether training on modelarts, default: False"
data_url: "Dataset url for obs"
train_url: "Training output url for obs"
checkpoint_url: "The location of checkpoint for obs"
data_path: "Dataset path for local"
output_path: "Training output path for local"
load_path: "The location of checkpoint for obs"
device_target: "Target device type, available: [Ascend, GPU, CPU]"
enable_profiling: "Whether enable profiling while training, default: False"
dataset: "Dataset to be trained and evaluated, choice: ['MR, SUBJ, SST2']"
train_epochs: "The number of epochs used to train."
pre_trained: 'If need load pre_trained checkpoint, default: False'
num_classes: 'Class for dataset'
batch_size: "Batch size for training and evaluation"
epoch_size: "Total training epochs."
weight_decay: "Weight decay."
keep_checkpoint_max: "keep the last keep_checkpoint_max checkpoint"
num_factors: "The Embedding size of MF model."
checkpoint_path: "The location of the checkpoint file."
eval_file_name: "Eval output file."
checkpoint_file_path: "The location of the checkpoint file."
```

在modelarts环境下执行模型训练及评估操作时，首先应在华为云对象存储服务obs下创建桶（比如textcnn），然后在桶内创建code文件夹。

由于脚本执行依赖于r1.3 版本modelzoo目录[textcnn](https://gitee.com/mindspore/mindspore/tree/r1.3/model_zoo/official/nlp/textcnn/)下的模块库，要求将网站textcnn目录下的代码（含子目录）整体拷贝至桶内code根目录下；同时，将本项目modelarts文件夹也拷贝至code根目录下。

在textcnn桶内分别创建 /data, /output, /logs目录，分别用于存放模型输入参数、生成checkpoint的模型参数、训练过程log内容。

## 执行训练脚本

结合推理服务场景需求，在modelarts平台训练 batchsize=1 的checkpoint模型训练。修订mr_config.yaml文件的如下字段：

```yaml
enable_modelarts: True
batch_size: 1
```

执行模型训练之前，需下载数据集。数据集使用[Movie Review Data](http://www.cs.cornell.edu/people/pabo/movie-review-data/)，可以从链接网站下载MR数据压缩包，解压后将rt-polarity.neg 和 rt-polarity.pos文件保存在obs桶的 /data 目录下。

华为云modelarts WEB UI完成算法管理、训练管理的相关配置，内容如下：

| 参数           | 说明                                         |
| -------------- | -------------------------------------------- |
| *AI引擎*       | Ascend-Powered-Engine： Mindspore-1.2.0-python3.7-aarch64 |
| *执行脚本*      | 指向 obs 桶内 /code/modelarts/train_start.py |
| *代码目录*      | 指向 obs 桶内 /code/                         |
| *训练输入*      | data_url， 指向 obs 桶内 /data/                         |
| *训练输出*      | train_url， 指向 obs 桶内 /output/                         |

启动训练，成功后出现logs输出内容：

```bash
epoch: 1 step: 9594, loss is 0.016411183
epoch time: 70598.192 ms, per step time: 7.359 ms
epoch: 2 step: 9594, loss is 0.025501017
epoch time: 10969.065 ms, per step time: 1.143 ms
epoch: 3 step: 9594, loss is 0.0016510997
epoch time: 10930.428 ms, per step time: 1.139 ms
epoch: 4 step: 9594, loss is 0.0023541125
epoch time: 10992.999 ms, per step time: 1.146 ms
train success
```

输出checkpoint模型参数保存为 obs://textcnn4modelarts/output/0/checkpoint/train_textcnn-4_9594.ckpt

## 执行精度评估脚本

完成上述模型训练后，可以执行精度评估脚本对得出的模型参数实施精度评估。修订mr_config.yaml文件的如下字段：

```yaml
enable_modelarts: True
batch_size: 1
load_path: "/cache/checkpoint_path/"
checkpoint_file_path: "train_textcnn-4_9594.ckpt"
```

华为云modelarts WEB UI完成算法管理、训练管理的相关配置，内容如下：

| 参数           | 说明                                         |
| -------------- | -------------------------------------------- |
| *AI引擎*       | Ascend-Powered-Engine： Mindspore-1.2.0-python3.7-aarch64 |
| *执行脚本*      | 指向 obs 桶内 /code/modelarts/eval_start.py |
| *代码目录*      | 指向 obs 桶内 /code/                         |
| *训练输入*      | data_url， 指向 obs 桶内 /data/              |
| *训练输入*      | checkpoint_url， 指向 obs 桶内 /output/0/checkpoint |
| *训练输出*      | train_url， 指向 obs 桶内 /output/           |

启动评估，成功后出现logs输出内容：

```bash
accuracy:  {'acc': 0.7743445692883895}
```

## 执行模型冻结脚本

完成上述模型训练、评估模型精度满足要求的基础上，可以执行模型冻结操作，生成推理服务所需模型文件。修订mr_config.yaml文件的如下字段：

```bash
enable_modelarts: True
batch_size: 1
load_path: "/cache/checkpoint_path/"
checkpoint_file_path: "train_textcnn-4_9594.ckpt"
```

华为云modelarts WEB UI完成算法管理、训练管理的相关配置，内容如下：

| 参数           | 说明                                         |
| -------------- | -------------------------------------------- |
| *AI引擎*       | Ascend-Powered-Engine： Mindspore-1.2.0-python3.7-aarch64 |
| *执行脚本*      | 指向 obs 桶内 /code/modelarts/export_start.py |
| *代码目录*      | 指向 obs 桶内 /code/                         |
| *训练输入*      | data_url， 指向 obs 桶内 /data/              |
| *训练输入*      | checkpoint_url， 指向 obs 桶内 /output/0/checkpoint |
| *训练输出*      | train_url， 指向 obs 桶内 /output/           |

启动冻结模型脚本，执行结束后冻结模型保存为obs://textcnn4modelarts/output/textcnn.air，将该模型下载并执行 /infer/convert 目录下的 convert.sh 脚本，可得出适用于推理服务的OM模型。
