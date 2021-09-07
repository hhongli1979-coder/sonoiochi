# 离线推理过程

## 准备容器环境

1、将源代码(infer)上传至服务器任意目录（如：/home/data/）,并进入该目录。

源码目录结构如下图所示：

```
.
|-- READMD.md					# 代码说明
|-- convert						# AIR to OM 转换脚本目录
|   |-- convert.sh
|   `-- textcnn.air
|-- data						# 数据/参数管理目录
|   |-- config						# 配置文件目录
|   |   |-- infer_label.txt
|   |   `-- textcnn.pipeline
|   |-- ids							# 预处理操作生成的ids数据目录
|   |-- input						# MR原始数据，作为推理数据预处理的输入
|   |   |-- rt-polarity.neg
|   |   `-- rt-polarity.pos
|   |-- labels						# 预处理操作生成的lables目标数据
|   `-- model						# OM模型文件
|       `-- textcnn_batch1.om
|-- mxbase						# mxbase推理目录
|   |-- CMakeLists.txt
|   |-- build.sh
|   `-- src							# C++及头文件源码目录
|       |-- TextcnnBase.cpp
|       |-- TextcnnBase.h
|       `-- main.cpp
|-- output
|   |-- mxbase_result.txt			# mxbase推理结果
|   `-- sdk_result					# sdk推理结果
`-- sdk
    |-- main.py						# sdk推理脚本
    `-- predata.py					# 语料预处理脚本
```

2、下载SDK安装包，将其上传至infer文件夹内（如/home/data/vgg16_mindspore_1.3.0_code/infer/）

- SDK版本号：2.0.1

- 下载路径：[mxManufacture-昇腾社区 (hiascend.com)](https://www.hiascend.com/software/mindx-sdk/sdk-detail)。下载后检查文档是否具备可执行属性，如不具备则执行chmod命令增加执行权限。

  Dockerfile文件内容：

  ~~~ dockerfile
  ARG FROM_IMAGE_NAME
  #基础镜像
  FROM $FROM_IMAGE_NAME
  ARG SDK_PKG
  #将SDK安装包拷贝到镜像中
  COPY ./$SDK_PKG . 
  #安装SDK
  RUN ./$SDK_PKG --install
  #使环境变量生效
  RUN /bin/bash -c "source ~/.bashrc"
  ~~~



3、编译推理镜像

```
#非root权限，需在指令前面加"sudo"
docker build -t infer_image --build-arg FROM_IMAGE_NAME=base_image:tag --build-arg SDK_PKG=sdk_pkg .
```

| 参数          | 说明                                                         |
| ------------- | ------------------------------------------------------------ |
| *infer_image* | 推理镜像名称，根据需求写入。                                 |
| *base_image*  | 基础镜像，可从[Ascend Hub](https://ascendhub.huawei.com/public-ascendhub/ascend-infer-x86)上下载 |
| *tag*         | 镜像tag，请根据实际配置，如：21.0.1。                        |
| *sdk_pkg*       | 下载的mxManufacture包名称，如 Ascend-mindxsdk-mxmanufacture_*{version}*_linux-*{arch}*.run |

注：指令末尾的”.“一定不能省略，这代表当前目录

4、启动容器

执行以下命令，启动容器实例。

```
bash docker_start_infer.sh docker_image:tag model_dir
```

| 参数           | 说明                                         |
| -------------- | -------------------------------------------- |
| *docker_image* | 推理镜像名称，推理镜像请从Ascend Hub上下载。 |
| *tag*          | 镜像tag，请根据实际配置，如：21.0.1。        |
| *model_dir*    | 推理容器挂载路径，本例中为/home/data         |

启动容器时会将推理芯片和数据路径挂载到容器中。

其中docker_start_infer.sh(/infer/docker_start_infer.sh)内容如下。

docker_start_infer.sh文件内容

```shell
#!/bin/bash
docker_image=$1
model_dir=$2

if [ -z "${docker_image}" ]; then
    echo "please input docker_image"
    exit 1
fi

if [ ! -d "${model_dir}" ]; then
    echo "please input model_dir"
    exit 1
fi

docker run -it \
           --device=/dev/davinci0 \  #请根据芯片的情况更改
           --device=/dev/davinci_manager \
           --device=/dev/devmm_svm \
           --device=/dev/hisi_hdc \
           -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
           -v ${model_dir}:${model_dir} \
           ${docker_image} \
           /bin/bash
```


## 预处理操作

1、模型转换
将air模型放入 ./infer/convert目录下，执行转换脚本 bash convert.sh。将转换生成的OM模型文件放入 ./infer/data/model目录下。

convert.sh文件内容
```
#!/bin/bash
air_name=$1
om_name=$2

if [ -z "${docker_image}" ]; then
    echo "please input AIR file name"
    exit 1
fi

if [ ! -d "${model_dir}" ]; then
    echo "please input OM output name"
    exit 1
fi

atc --model=${air_name} \
    --framework=1 \
    --soc_version=Ascend310 \
    --output=${om_name}

```

2、语料预处理

执行推理之前，需进行数据集语料预处理。数据集使用[Movie Review Data](http://www.cs.cornell.edu/people/pabo/movie-review-data/)，可以从链接网站下载MR数据压缩包，解压后将rt-polarity.neg 和 rt-polarity.pos文件保存在 ./infer/data/input目录下。

在shell中执行：
```
	cd sdk
	python3 predata.py
```
预处理后的数据保存于 ./infer/data/ids 和 ./infer/data/labels 目录下。

此处语料预处理脚本及生成数据适用于 SDK 和 mxbase 两种推理方式。
 
## MindX SDK推理
预先准备MindX SDK编排文件存放于 ./infer/data/config 目录，内容如下：
```
{
    "im_bertbase": {
        "stream_config": {
            "deviceId": "0"
        }, 
        "appsrc0": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0"
        },
        "mxpi_tensorinfer0": {
            "props": {
                "dataSource": "appsrc0",
                "modelPath": "../data/model/textcnn_batch1.om"
            },
            "factory": "mxpi_tensorinfer",
            "next": "mxpi_dataserialize0"
        },
        "mxpi_dataserialize0": {
            "props": {
                "outputDataKeys": "mxpi_tensorinfer0"
            },
            "factory": "mxpi_dataserialize",
            "next": "appsink0"
        },
        "appsink0": {
            "factory": "appsink"
        }
    }
}
```

进入 ./infer/sdk 子目录，运行SDK推理脚本开启推理过程。

SDK推理命令：
```
	cd sdk
	python3 main.py
```
SDK推理结果保存于 ./infer/output/sdk_result 目录下。 推理过程中,推理精度及性能统计结果在屏幕打印输出,如下示例：
```
==============================================================
Totol ids input is: 1068,    NegNum: 534,    PosNum: 534
TP=414,    FP=121,    FN= 120
Precision:  0.773832 
Recall:  0.775281 
F1:  0.774556 
==============================================================
Infer images sum: 1068, cost total time: 1.315436 sec.
The throughput: 811.898031 bin/sec.
```
## mxBase推理

1、添加环境变量。

通过**vi ~/.bashrc**命令打开~/.bashrc文件，将下面的环境变量添加进当前环境，添加好环境变量以后退出文件编辑，执行**source ~/.bashrc**使环境变量生效。

```bash
export ASCEND_HOME="/usr/local/Ascend"
export ASCEND_VERSION="nnrt/latest"
export ARCH_PATTERN="."
export LD_LIBRARY_PATH="${MX_SDK_HOME}/lib/modelpostprocessors:${LD_LIBRARY_PATH}"
export MXSDK_OPENSOURCE_DIR="${MX_SDK_HOME}/opensource"
```
2、进入 ./infer/mxbase 目录，执行指令**bash build.sh**

shell脚本build.sh内容如下：

```
path_cur=$(dirname $0)
echo "current dir is: ${path_cur}"
ASCEND_HOME=$LOCAL_ASCEND

function check_env()
{
    # set ASCEND_VERSION to ascend-toolkit/latest when it was not specified by user
    if [ ! "${ASCEND_VERSION}" ]; then
        export ASCEND_VERSION=ascend-toolkit/latest
        echo "Set ASCEND_VERSION to the default value: ${ASCEND_VERSION}"
    else
        echo "ASCEND_VERSION is set to ${ASCEND_VERSION} by user"
    fi

    if [ ! "${ARCH_PATTERN}" ]; then
        # set ARCH_PATTERN to ./ when it was not specified by user
        export ARCH_PATTERN=./
        echo "ARCH_PATTERN is set to the default value: ${ARCH_PATTERN}"
    else
        echo "ARCH_PATTERN is set to ${ARCH_PATTERN} by user"
    fi
}

function build_textcnn()
{
    cd $path_cur
    old_mxbaseResult="../output/mxbase_result.txt"
    if [ -f "$old_mxbaseResult" ]; then
        rm -rf $old_mxbaseResult
        echo "delete $old_mxbaseResult success! "
    fi
    rm -rf /tmp/*
    rm -rf build
    mkdir -p build
    cd build
    cmake ..
    make
    ret=$?
    if [ ${ret} -ne 0 ]; then
        echo "Failed to build textcnn."
        exit ${ret}
    fi
    make install
}

check_env
build_textcnn
```

3、在 mxbase目录下执行 **./textcnn ../data/ 1**，推理结果保存在 ./infer/output/目录下的mxbase_result.txt文件。同时，推理精度及性能统计结果在屏幕打印输出,如下示例：
```
I0906 01:55:28.975370 43893 main.cpp:106] ==============================================================
I0906 01:55:28.975379 43893 main.cpp:108] Precision: 0.773832
I0906 01:55:28.975411 43893 main.cpp:110] recall: 0.775281
I0906 01:55:28.975419 43893 main.cpp:111] F1 Score: 0.774556
I0906 01:55:28.975428 43893 main.cpp:112] ==============================================================
I0906 01:55:28.980497 43893 DeviceManager.cpp:90] DestroyDevices begin
I0906 01:55:28.980520 43893 DeviceManager.cpp:92] destory device:0
I0906 01:55:29.615650 43893 DeviceManager.cpp:98] aclrtDestroyContext successfully!
I0906 01:55:30.600427 43893 DeviceManager.cpp:106] DestroyDevices successfully
I0906 01:55:30.600698 43893 main.cpp:120] Infer images sum 1068, cost total time: 717.156 ms.
I0906 01:55:30.600730 43893 main.cpp:121] The throughput: 1489.22 bin/sec.
```


*精度说明：*

为更准确反映推理精度，本项目使用gitee网站mindspore r1.3 版本[modelzoo](https://gitee.com/mindspore/mindspore/tree/r1.3/model_zoo/official/nlp/textcnn/)提供的训练代码 ，在910服务器上训练 BatchSize=1 的模型，用于本推理过程。

由于训练过程在 epoch=4 结束时 loss 值存在一定抖动，生成模型的 eval.py 输出精度也略微变化。本人操作时冻结的checkpoint文件对应的eval输出精度为77.4%. 使用本代码进行SDK推理及mxbase推理时统计精度也为77.4%，与训练模型保持了一致。


# ModelArts脚本
modelarts脚本运行于华为云modelarts一站式开发平台，提供TextCnn模型训练、模型评估和模型冻结等功能，代码目录结构如下：
```
modelarts
|-- eval_start.py               # 模型精度评估脚本
|-- export_start.py             # 模型冻结脚本
`-- train_start.py              # 模型训练脚本
```

借鉴gitee网站mindspore r1.3 版本modelzoo目录[textcnn](https://gitee.com/mindspore/mindspore/tree/r1.3/model_zoo/official/nlp/textcnn/)脚本参数引入方式，本项目脚本参数从根目录下 mr_config.yaml 文件读取。如需设定或更改脚本参数，请在脚本运行前修订mr_config.yaml相关字段。

mr_config.yaml 文件内容如下：
```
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

```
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
```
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

```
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
```
accuracy:  {'acc': 0.7743445692883895}
```

## 执行模型冻结脚本

完成上述模型训练、评估模型精度满足要求的基础上，可以执行模型冻结操作，生成推理服务所需模型文件。修订mr_config.yaml文件的如下字段：

```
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

