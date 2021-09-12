# 离线推理过程

## 准备容器环境

1、将源代码(om_infer)上传至服务器任意目录（如：/home/data/）,并进入该目录。

源码目录结构如下图所示：

```
.
|-- README.md            # 代码说明
|-- convert              # AIR to OM 转换脚本目录
|   |-- bgcf.air         
|   |-- bgcf.om
|   |-- convert_bgcf_om.sh
|   |-- fusion_result.json
|   `-- kernel_meta
|-- data                 # 数据/参数管理目录
|   |-- config
|   |   `-- bgcf.pipeline
|   |-- eval             # 模型精度验证数据
|   |   |-- item_deg_dict.pkl
|   |   |-- item_full_set.pkl
|   |   |-- test_inputs.pkl
|   |   |-- test_set.pkl
|   |   `-- train_set.pkl
|   `-- model            # OM模型文件
|       `-- bgcf.om
`-- infer
    |-- mxbase           # mxbase推理目录
    |   |-- main.cpp
    |   |-- predata.py
    |   `-- run.sh
    |-- output           # mxbase推理结果
    |   |-- mxbase_item_rep.txt
    |   `-- mxbase_user_rep.txt
    `-- sdk
        |-- eval.py      # sdk 精度验证脚本
        |-- eval.sh
        |-- infer.py     # sdk推理脚本
        `-- infer.sh

```

2、下载SDK安装包，将其上传至infer文件夹内（如/home/data/bgcf_mindspore_1.2.0_code/om_infer/）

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
将air模型放入 ./convert目录下，执行转换脚本 bash convert_om.sh  xxx.air  xx。得到对应的om模型.

convert_om.sh文件内容
```
#!/bin/bash

if [ $# -ne 2 ]
then
  echo "Wrong parameter format."
  echo "Usage:"
  echo "         bash $0 [INPUT_AIR_PATH] [OUTPUT_OM_PATH_NAME]"
  echo "Example: "
  echo "         bash convert_om.sh  xxx.air  xx"

  exit 1
fi

input_air_path=$1
output_om_path=$2


echo "Input AIR file path: ${input_air_path}"
echo "Output OM file path: ${output_om_path}"

atc --input_format=NCHW \
    --framework=1 \
    --model="${input_air_path}" \
    --output="${output_om_path}" \
    --soc_version=Ascend310

```

2、数据预处理

执行推理之前，需进行数据集语料预处理。在 modelarts 上执行 eval.py 完成后得到的 *.pkl 文件放入 ./data/eval 目录下。

此处生成数据适用于 SDK 和 mxbase 两种推理方式。

## MindX SDK推理
预先准备MindX SDK编排文件存放于 ./data/config 目录，内容如下：
```
{
    "bgcf_gnn": {
        "stream_config": {
            "deviceId": "0"
        },
        "appsrc0": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:0"
        },
        "appsrc1": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:1"
        },
        "appsrc2": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:2"
        },
        "appsrc3": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:3"
        },
        "appsrc4": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:4"
        },
        "appsrc5": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:5"
        },
        "appsrc6": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_tensorinfer0:6"
        },
        "mxpi_tensorinfer0": {
            "props": {
                "dataSource":"appsrc0,appsrc1,appsrc2,appsrc3,appsrc4,appsrc5,appsrc6",
                "modelPath": "../../data/model/bgcf.om"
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
            "props": {
                "blocksize": "4096000"
            },
            "factory": "appsink"
        }
    }
}
```

进入 ./infer/sdk 子目录，运行SDK推理脚本开启推理过程。

SDK推理命令：
```
	cd sdk
	bash eval.sh  # 该脚本是 精度验证脚本， 如需使用推理脚本请使用 bash infer.sh
```
SDK推理结果保存于 ./infer/output/sdk_result 目录下。 推理过程中,推理精度及性能统计结果在屏幕打印输出,如下示例：

```
(7068, 192)
(3570, 192)
epoch:600,      recall_@10:0.10289,     recall_@20:0.15531,     ndcg_@10:0.07467,    ndcg_@20:0.09250,   sedp_@10:0.01945,     sedp_@20:0.01550,    nov_@10:7.57716,    nov_@20:7.79069

```
## mxBase推理

推理脚本置于 infer/mxbase目录下。

需要先执行predata.py 脚本得到 dataset 文件夹

然后执行 run.sh 脚本进行推理 ( 执行前请根据需要更改 MX_SDK_HOME 目录)

脚本run.sh内容如下：

```
# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -e

CUR_PATH=$(cd "$(dirname "$0")" || { warn "Failed to check path/to/run.sh" ; exit ; } ; pwd)

# Simple log helper functions
info() { echo -e "\033[1;34m[INFO ][MxStream] $1\033[1;37m" ; }
warn() { echo >&2 -e "\033[1;31m[WARN ][MxStream] $1\033[1;37m" ; }

export MX_SDK_HOME="/home/xxx/mxVision-2.0.2"   
export LD_LIBRARY_PATH="${MX_SDK_HOME}/lib":"${MX_SDK_HOME}/opensource/lib":"${MX_SDK_HOME}/opensource/lib64":"/usr/local/Ascend/ascend-toolkit/latest/acllib/lib64":${LD_LIBRARY_PATH}
export GST_PLUGIN_SCANNER="${MX_SDK_HOME}/opensource/libexec/gstreamer-1.0/gst-plugin-scanner"
export GST_PLUGIN_PATH="${MX_SDK_HOME}/opensource/lib/gstreamer-1.0":"${MX_SDK_HOME}/lib/plugins"

# complie
g++ main.cpp -I "${MX_SDK_HOME}/include/" -I "${MX_SDK_HOME}/opensource/include/" -L "${MX_SDK_HOME}/lib/" -L "${MX_SDK_HOME}/opensource/lib/" -L "${MX_SDK_HOME}/opensource/lib64/" -std=c++11 -D_GLIBCXX_USE_CXX11_ABI=0 -Dgoogle=mindxsdk_private -fPIC -fstack-protector-all -g -Wl,-z,relro,-z,now,-z,noexecstack -pie -Wall -lglog -lmxbase -lmxpidatatype -lplugintoolkit -lstreammanager -lcpprest -lmindxsdk_protobuf -o main

# run
./main


```

3、得到的结果会保存在 ./infer/output 目录，得到的结果是由两个矩阵组成的，分别保存为 mxbase_item_rep.txt  mxbase_user_rep.txt ，

*精度说明：*

为更准确反映推理精度，本项目使用gitee网站mindspore r1.3 版本[modelzoo](https://gitee.com/mindspore/mindspore/tree/r1.3/model_zoo/official/nlp/textcnn/)提供的训练代码 ，在910服务器上训练模型，用于本推理过程。

由于训练过程 loss 值存在一定抖动，生成模型的 eval.py 输出精度也略微变化。本人操作时冻结的checkpoint文件对应的eval输出精度Recall@20为0.15524. 使用本代码进行SDK推理及mxbase推理时统计精度也为0.15531，与训练模型保持了一致。

