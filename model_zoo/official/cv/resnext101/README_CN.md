# 目录

# 简述

### ResNeXt101说明

ResNeXt是一个简单、高度模块化的图像分类网络架构。ResNeXt的设计为统一的、多分支的架构，该架构仅需设置几个超参数。此策略提供了一个新维度，我们将其称为“基数”（转换集的大小），它是深度和宽度维度之外的一个重要因素。ResNeXt模型用一种平行堆叠相同与哦噗结构的blocks代替原来ResNet的三层卷积的block，在不明显增加参数数量级的情况下提升了模型的准确率，同时由于拓扑结构相同，超参数也减少了，便于模型移植。ResNeXt有不同的网络层数，常用的有50-layer、101-layer。

本次提供的是101-layer的ResNeXt网络。

[论文](https://arxiv.org/abs/1611.05431)：  Xie S, Girshick R, Dollár, Piotr, et al. Aggregated Residual Transformations for Deep Neural Networks. 2016.

### 模型架构

ResNeXt整体网络架构如下：

[链接](https://arxiv.org/abs/1611.05431)

### 特性

#### 混合精度

采用[混合精度](https://www.mindspore.cn/docs/programming_guide/zh-CN/master/enable_mixed_precision.html)的训练方法使用支持单精度和半精度数据来提高深度学习神经网络的训练速度，同时保持单精度训练所能达到的网络精度。混合精度训练提高计算速度、减少内存使用的同时，支持在特定硬件上训练更大的模型或实现更大批次的训练。

以FP16算子为例，如果输入数据类型为FP32，MindSpore后台会自动降低精度来处理数据。用户可打开INFO日志，搜索“reduce precision”查看精度降低的算子。

### 环境要求

- 硬件（Ascend或GPU）
    - 准备Ascend或GPU处理器搭建硬件环境。
- 框架
    - [MindSpore](https://www.mindspore.cn/install)
- 如需查看详情，请参见如下资源：
    - [MindSpore教程](https://www.mindspore.cn/tutorials/zh-CN/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/docs/api/zh-CN/master/index.html)

# 训练

### 数据集

使用的数据集：[ImageNet](http://www.image-net.org/)

- 数据集大小：约125G, 共1000个类，包含120万张彩色图像
  - 训练集：120G，120万张图像
  - 测试集：5G，5万张图像
- 数据格式：RGB图像。
  - 注：数据在src/dataset.py中处理

### 训练过程

1. **单击“下载模型脚本”，下载软件包。**

   - 下载模型脚本：下载训练和推理的脚本文件。
   - 下载模型：下载模型文件。

   

2. **将源码上传至训练服务器任意目录并解压（如：“/root/RMX/”）。**

   

   ```
   # 在环境上执行
   unzip Resnext101_for_MindSpore_1.3._code.zip
   cd Resnext101_for_MindSpore_1.3._code && dos2unix `find . *.sh`
   ```

**3.编译镜像**

```shell
docker build -t docker_image --build-arg FROM_IMAGE_NAME=base_image:tag .
```

***参数说明：***

| 参数         | 说明                                                         |
| ------------ | ------------------------------------------------------------ |
| docker_image | 镜像名称，请根据实际写入。##自己定义的一个新的镜像的名字     |
| base_image   | 基础镜像，可从Ascend hub上下载。https://ascendhub.huawei.com/#/detail/ |
| tag          | 镜像的版本，请根据实际配置，如：21.0.1                       |

a. 首先我们要先看自己的裸机是x86架构还是arm架构,

```
uname -a 
```

b.我们根据上面的选择下载基础镜像的版本

命令行实例

```
docker build -t resnext101ms --build-arg FROM_IMAGE_NAME=ascendhub.huawei.com/public-ascendhub/ascend-mindspore-x86:21.0.1 .
```

**4.启动容器**

命令如下

```shell
bash scripts/docker_start.sh docker_image data_dir model_dir
```

命令行实例

```shell
bash scripts/docker_start.sh resnext101ms infer/data/images/imagenet /root/RMX/Resnext101_for_MindSpore_1.3._code/
```

**5.训练**

用法：

```
Ascend:
    # 分布式训练示例（8卡）
    bash run_distribute_train.sh RANK_TABLE_FILE DATA_PATH
    # 单机训练
    bash run_standalone_train.sh DEVICE_ID DATA_PATH

```

**参数说明：**

RANK_TABLE_FILE的获取：

​	(1)通过[hccl_tools](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools)找到hccl_tools.py,将其复制在/RMX/Resnext101_for_MindSpore_1.3._code/src中

​	(2)命令行如下（在裸机上）：	

```shell
cd /root/RMX/Resnext101_for_MindSpore_1.3._code/src
python hccl_tools.py --device_num "[0,8)"
```

经过这一步我们得到hccl_8p_01234567_182.138.104.162.json文件



```shell
# Ascend分布式训练示例（在容器中，8卡）
bash scripts/run_distribute_train.sh src/hccl_8p_01234567_127.0.0.1.json infer/data/images/imagenet/train
# Ascend单机训练示例/
bash scripts/run_standalone_train.sh 0 infer/data/images/imagenet/train
```



**6.开始测试**

您可以通过Shell脚本训练：

```shell
##命令行
bash scripts/run_eval.sh DEVICE_ID DATA_PATH CHECKPOINT_FILE_PATH PLATFORM
```

```shell
##样例
bash scripts/run_eval.sh 0 infer/data/images/imagenet/val /root/RMX/resnext/output/2021-08-02_time_02_13_45/ckpt_0/0-100_10009.ckpt Ascend
```

**********************************************************************

**
**
**        start create network
**
**







Ascend8卡上模型测试的精度

**********************************************************************

**********************************************************************

![image-20210803222315286](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803222315286.png)

### 转换AIR模型

用法

```shell
python export.py --device_target [PLATFORM] --checkpoint_file_path [CKPT_PATH] --filename [FILE_NAME] --file_format [EXPORT_FORMAT] --config_path [CONFIG_PATH]
```

示例

```shell
python export.py --device_target Ascend --checkpoint_file_path /root/RMX/resnext/output/2021-07-31_time_08_27_42/ckpt_0/0-150_1251.ckpt --file_format AIR
```

结果生成resnext101.air的文件

![image-20210803220741141](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803220741141.png)



# 推理



### MxBase推理



### sdk推理

#### 推理数据准备

1、获取数据。

请用户自行准备好数据集，例如我们以imagenet数据集为例。

数据集的存储目录格式如下。

--

​	-- train/

​	--train_label.txt

​	--val/

​	--val_label.txt

#### 模型转换

步骤1、单击下载模型脚本和下载模型，下载所需要的包

如

```
（1）创建个名为“infer”的文件夹，将resnext101_8p.air放在里面
（2）在infer文件夹下建立一个名为“convert”的文件夹，放aipp.config配置文件
```

AIR模型为在昇腾910服务器上导出的模型，导出AIR模型的详细步骤请参考“模型训练过程中”的最后一步--“将.ckpt转换为.air”

步骤2、准备AIPP配置文件。

AIPP需要配置aipp.config文件，在ATC转换的过程中插入AIPP算子，即可与DVPP处理后的数据无缝对接，AIPP参数配置请参见《[CANN 开发辅助工具指南 (推理)](https://support.huawei.com/enterprise/zh/ascend-computing/cann-pid-251168373?category=developer-documents&subcategory=auxiliary-development-tools)》中“ATC工具使用指南”。

*我们从其他的推理模型中复制这一文件"aipp.config"*

aipp.config

```
aipp_op {
    aipp_mode: static
    input_format : RGB888_U8

    rbuv_swap_switch : true

    mean_chn_0 : 0
    mean_chn_1 : 0
    mean_chn_2 : 0
    min_chn_0 : 123.675
    min_chn_1 : 116.28
    min_chn_2 : 103.53
    var_reci_chn_0 : 0.0171247538316637
    var_reci_chn_1 : 0.0175070028011204
    var_reci_chn_2 : 0.0174291938997821
}
```



步骤3、编译推理镜像

```shell
docker build -t infer_image --build-arg FROM_IMAGE_NAME=base_image:tag --build-arg SDK_PKG=sdk_pkg
```

参数说明

| 参数        | 说明                                                         |
| ----------- | ------------------------------------------------------------ |
| infer_image | 推理镜像名称，根据实际写入                                   |
| base_image  | 基础镜像，可从Ascend Hub上下载。推理镜像名称，推理镜像请从Ascend Hub（[AscendHub (huawei.com)](https://ascendhub.huawei.com/#/detail/ascend-infer-arm)）上下载。要根据你的电脑是属于arm还是x86来下载镜像，我们下载的镜像是ascendhub.huawei.com/public-ascendhub/ascend-infer-arm:21.0.1 |
| tag         | 镜像版本号，请根据实际配置，如：21.0.1                       |
| sdk_pkg     | 下载的mxManufacture包名称，如Ascend-mindxsdk-mxmanufacture_20.2.0_linux-aarch64.run |

```shell
实例：
docker build -t resnext101msarm_infer --build-arg FROM_IMAGE_NAME=ascendhub.huawei.com/public-ascendhub/ascend-infer-arm:21.0.1 --build-arg SDK_PKG=Ascend-mindxsdk-mxmanufacture_20.2.0_linux-aarch64.run .
```

**说明：**最后的"."不要忘记

![image-20210802144940053](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210802144940053.png)



步骤4、按照以下命令，启动容器

B类模型中没有docker_start_infer.sh脚本，我们从[ResNet-50-昇腾社区 (hiascend.com)](https://www.hiascend.com/zh/software/modelzoo/detail/C/ea8c34895d1b4697b3f1e940da1e97d2)找一个推理模型，从中拷贝这个脚本



```shell
bash docker_start_infer.sh infer_image model_dir data_dir
```

参数说明：

| 参数        | 说明                                        |
| ----------- | ------------------------------------------- |
| infer_image | 镜像的实际名称,如：resnext101msarm_infer    |
| model_dir   | 推理模型的路径，如：/root/RMX/resnext/      |
| data_path   | 数据路径，如：“/data/imagenet_val/imagenet" |

命令行实例

```shell
bash infer/docker_start_infer.sh infer_image model_dir /data/imagnet_val
```



步骤5、执行下面的命令将.air模型转换成.om模型

```shell
bash convert/convert_om.sh air_path om_path aipp_cfg_path
```

**说明**：

```shell
实例：
bash convert/convert_om.sh resnext101_8p.air convert/resnext101_8p convert/aipp.config
```

***结果***

![image-20210804174250737](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210804174250737.png)

convert_om.sh脚本内容

```shell
#!/bin/bash

if [ $# -ne 3 ]
then
  echo "Wrong parameter format."
  echo "Usage:"
  echo "         bash $0 INPUT_AIR_PATH OUTPUT_OM_PATH_NAME"
  echo "Example: "
  echo "         bash convert_om.sh ./models/ssd-500_458_on_coco.air ./models/ssd-500_458_on_coco"

  exit 255
fi

input_air_path=$1
output_om_path=$2
aipp_cfg=$3

export ASCEND_ATC_PATH=/usr/local/Ascend/atc/bin/atc
export LD_LIBRARY_PATH=/usr/local/Ascend/atc/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/python3.7.5/bin:/usr/local/Ascend/atc/ccec_compiler/bin:/usr/local/Ascend/atc/bin:$PATH
export PYTHONPATH=/usr/local/Ascend/atc/python/site-packages:/usr/local/Ascend/atc/python/site-packages/auto_tune.egg/auto_tune:/usr/local/Ascend/atc/python/site-packages/schedule_search.egg
export ASCEND_OPP_PATH=/usr/local/Ascend/opp

export ASCEND_SLOG_PRINT_TO_STDOUT=1

echo "Input AIR file path: ${input_air_path}"
echo "Output OM file path: ${output_om_path}"
echo "AIPP cfg file path: ${aipp_cfg}"

atc --input_format=NCHW \
--framework=1 \
--model=${input_air_path} \
--output=${output_om_path} \
--soc_version=Ascend310 \
--disable_reuse_memory=0 \
--insert_op_conf=${aipp_cfg} \
--precision_mode=allow_fp32_to_fp16  \
--op_select_implmode=high_precision
```



#### 推理过程

步骤1、启动容器

按照以下命令，启动容器

```shell
bash docker_start_infer.sh infer_image *model_dir* data_dir
```

命令行实例

```shell
bash infer/docker_start_infer.sh infer_image model_dir /data/imagnet_val
```



步骤2、安装MindX SDK开发套件。

- 下载路径：https://www.hiascend.com/software/mindx-sdk/sdk-detail

- 配套版本：2.0.1

- 安装操作请参见《[mxManufacture 用户指南](https://ascend.huawei.com/#/software/mindx-sdk/sdk-detail)》[安装MindX SDK开发套件_昇腾MindX SDK (2.0.1)_mxManufacture 用户指南_使用命令行方式开发_环境准备_华为云 (huaweicloud.com)](https://support.huaweicloud.com/ug-mfac-mindxsdk201/atlasmx_02_0039.html)

  ***注意！！！！***

  **安装的时候必须看本机是x86架构还是arm架构

  ```
  在root用户下输入以下命令：
  uname -a
  结果如下，我们可以看出这是arm架构的
  ```

  ![image-20210803111802601](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803111802601.png)

  接着我们从下载路径中选择我们想要的版本：2.0.1

  ![image-20210803112101179](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803112101179.png)

  将该下载包存放在我们的模型目录下RMX/resnext/infer

  安装步骤

  1、以软件包的安装用户登录安装环境。

  2、将MindX SDK开发套件包上传到安装环境的任意路径下（如：“/root/RMX/resnext/infer”）并进入套件包所在路径。

  3、增加对套件包的可执行权限：

  ```shell
  chmod +x Ascend-mindxsdk-mxmanufacture_2.0.1_linux-aarch64.run
  ```

  4、执行如下命令，校验套件包的一致性和完整性：

  ```shell
  ./Ascend-mindxsdk-mxmanufacture_2.0.1_linux-aarch64.run --check
  ```

  若显示如下信息，说明套件包满足一致性和完整性：

  ```
  Verifying archive integrity...  100%   SHA256 checksums are OK. All good.    
  ```

  5、创建MindX SDK开发套件包的安装路径。

  - ​		若用户想指定安装路径，需要先创建安装路径。以安装路径“/home/work/MindX_SDK”为例：

  ```shell
  mkdir -p /home/work/MindX_SDK
  ```

  - 若用户未指定安装路径，软件会默认安装到MindX SDK开发套件包所在的路径。

  6、安装MindX SDK开发套件包。

  - ​	若用户指定了安装路径。以安装路径“/home/work/MindX_SDK”为例：

  ```shell
  ./Ascend-mindxsdk-mxmanufacture_2.0.1_linux-aarch64.run --install --install-path=/home/work/MindX_SDK
  ```

  - 若用户未指定安装路径：

  ```shell
  ./Ascend-mindxsdk-mxmanufacture_2.0.1_linux-aarch64.run --install
  ```

  ![image-20210803113503558](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803113503558.png)

  ![image-20210803113544581](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803113544581.png)***说明*：**MindX SDK安

  *安装路径请与推理脚本所在路径保持一致，如“/root/RMX/resnext/infer”。*

步骤3、准备模型推理文件

1. 将相似模型的软件包中“infer/sdk/resnet”目录下的models目录、pipeline目录拷贝到

“/root/RMX/resnext/infer/mxManufacture-2.0.1/samples/mxManufacture/python”

目录。同名文件会被直接覆盖，若想保留原有文件，可先将“/home/HwHiAiUser/mxManufacture/samples/mxManufacture/python”目录下的同名文件重命名备份。

2. 将“infer/sdk/resnet/python_resnet”目录下的文件拷贝到“/home/HwHiAiUser/mxManufacture/samples/mxManufacture/python”目录。

3. 进入模型文件所在目录“/mxManufacture/samples/mxManufacture/python/models/resnet”，把推理所需的文件拷贝到resnet文件夹下。

![image-20210804180428300](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210804180428300.png)

4. 进入“/home/HwHiAiUser/mxManufacture/samples/mxManufacture/python/pipeline”目录。

根据实际情况修改resnet50.pipeline文件中图片规格、模型路径、配置文件路径和标签路径。

resnet50.pipeline

```
{
    "im_resnet50": {
        "stream_config": {
            "deviceId": "0"
        },
        "appsrc1": {
            "props": {
                "blocksize": "409600"
            },
            "factory": "appsrc",
            "next": "mxpi_imagedecoder0"
        },
        "mxpi_imagedecoder0": {
            "props": {
                "handleMethod": "opencv"
            },
            "factory": "mxpi_imagedecoder",
            "next": "mxpi_imageresize0"
        },
        "mxpi_imageresize0": {
            "props": {
                "handleMethod": "opencv",
                "resizeType": "Resizer_Stretch",
               😊 "resizeHeight": "224",
               😊 "resizeWidth": "224"
            },
            "factory": "mxpi_imageresize",
            "next": "mxpi_tensorinfer0"
        },
        "mxpi_tensorinfer0": {
            "props": {
                "dataSource": "mxpi_imageresize0",
                
                😊modelPath": "./models/resnet/resnext101_8p.om",
                "waitingTime": "2000",
                "outputDeviceId": "-1"
            },
            "factory": "mxpi_tensorinfer",
            "next": "mxpi_classpostprocessor0"
        },
        "mxpi_classpostprocessor0": {
            "props": {
                "dataSource": "mxpi_tensorinfer0",
                😊"postProcessConfigPath": "./models/resnet/resnet50.cfg",
                😊"labelPath": "./models/resnet/imagenet1000_clsidx_to_labels.names",
               😊 "postProcessLibPath": "../../../lib/modelpostprocessors/libresnet50postprocess.so"
            },
            "factory": "mxpi_classpostprocessor",
            "next": "mxpi_dataserialize0"
        },
        "mxpi_dataserialize0": {
            "props": {
                "outputDataKeys": "mxpi_classpostprocessor0"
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



**参数说明：**

- resizeHeight：模型高度，请根据模型的实际尺寸输入。
- resizeWidth：模型宽度，请根据模型的实际尺寸输入。
- modelPath：模型路径，请根据模型实际路径修改。
- postProcessConfigPath：模型配置文件路径，请根据模型配置文件的实际路径修改。
- labelPath：标签文件路径，请根据标签文件的实际路径修改。

**说明：**

![image-20210803180052119](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210803180052119.png)

5. 进入“mxManufacture/samples/mxManufacture/python”目录。

根据实际情况修改main.py文件中的 **pipeline**、 **dir_name**和 ***res_dir_name***文件路径。



```shell
# import StreamManagerApi.py
from StreamManagerApi import *
import os
import cv2
import json
import numpy as np
import MxpiDataType_pb2 as MxpiDataType
import datetime

if __name__ == '__main__':
    # init stream manager
    streamManagerApi = StreamManagerApi()
    ret = streamManagerApi.InitManager()
    if ret != 0:
        print("Failed to init Stream manager, ret=%s" % str(ret))
        exit()

    # create streams by pipeline config file
    with open("./pipeline/resnet101.pipeline", 'rb') as f:
        pipelineStr = f.read()
    ret = streamManagerApi.CreateMultipleStreams(pipelineStr)

    if ret != 0:
        print("Failed to create Stream, ret=%s" % str(ret))
        exit()

    # Construct the input of the stream
    dataInput = MxDataInput()

    dir_name = sys.argv[1]
    res_dir_name = sys.argv[2]
    file_list = os.listdir(dir_name)
    if not os.path.exists(res_dir_name):
        os.makedirs(res_dir_name)
    for file_name in file_list:
```

6. 运行推理服务。

进入“mxManufacture/samples/mxManufacture/python”目录，执行推理命令。

```shell
bash run.sh /data/imagnet_val/imagenet/ resnext101_8p_result
```

参数说明：

- 参数1：验证集路径。注意在传参时验证集目录后需要加“/”。
- 参数2：推理结果保存路径。



![image-20210804191648475](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210804191648475.png)

7.性能统计。

a. 打开性能统计开关。将“enable_ps”参数设置为true，“ps_interval_time”参数设置为6。

/root/RMX/resnext/infer/mxManufacture-2.0.1/config/sdk.conf

![image-20210804191839865](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210804191839865.png)

b. 执行run.sh脚本。

```
bash run.sh /data/imagnet_val/imagenet/ resnext101_8p_result
```

c. 在日志目录“/home/HwHiAiUser/mxManufacture/logs/”查看性能统计结果。



d.进入“/mxManufacture/samples/mxManufacture/python”目录。

1. 将软件包中classification_task_metric.py文件拷贝到该目录下。
2. 执行命令计算推理精度。

```
python3.7 classification_task_metric.py resnext101_8p_result/ /data/imagnet_val/val_lable.txt ./ ./resnext101_8p_result.json
```

参数说明：

- 第一个参数（resnet50_npu_result/）：推理结果保存路径。
- 第二个参数（./val_label.txt）：验证集标签文件。
- 第三个参数（./）：精度结果保存目录。
- 第四个参数（./result.json）：结果文件。

8. 查看推理精度结果。

```shell
cat result.json
```



# 在Modelarts上的应用

如果要在modelarts上进行模型的训练，可以参考modelarts的官方指导文档(https://support.huaweicloud.com/modelarts/)
开始进行模型的训练和模型冻结，具体操作如下：

- 任务类型: 图像分类
- 支持的框架引擎: Ascend-Powered-Engine-Mindspore-1.2.0-python3.7-aarch64
- 算法输入:
  - obs数据集路径
- 算法输出:
  - 训练生成的ckpt模型

### 1. 数据集准备

下载cifar10数据集用于modelarts上的模型训练，数据集目录为

```
|-----train  #共10个类别
	  |----0
	  		 |----xxx.jpeg
	  		 |----xxx.jpeg
	  		 ......
	  |----1
	  |----2
	  |----3
	  .....
|-----val    #共10个类别
	  |----0
	  |----1
	  |----2
	  |----3
	  .....
```



### 2. 训练过程

**2.1****先创建一个obs桶，如：”resnext01“**

![image-20210823111026181](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210823111026181.png)

**2.2 创建成功后，打开你创建的obs桶，创建如下所示四个文件夹**

![image-20210823111312698](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210823111312698.png)

```
|-----code#存放ResNext101所有的代码，将模型的代码全部上传到这个文件夹，上传代码前先把default_config.yaml中的enable_modelarts参数设置为true
|-----dataset   #存放数据集
|-----logs      #用于存放训练日志
|-----output    #用于存放训练模型.ckpt、冻结模型.air等 
```



**2.3 打开ModelArts管理控制平台**

2.3.1 ”算法管理“ -->"我的算法"-->创建算法

![image-20210823112512400](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210823112512400.png)

参数说明

| 参数     | 说明                                                         |
| -------- | ------------------------------------------------------------ |
| 名称     | 你创建的算法的名称，可自定义                                 |
| AI引擎   | 选择Ascend-Powered-Engine-Mindspore-1.2.0-python3.7-aarch64  |
| 代码目录 | 选择你的代码所在的目录                                       |
| 启动文件 | 选择modelarts目录下的"start_run.py"文件                      |
| 超参     | 可以在modelarts界面上设置超参数，这些超参数的名称和类型必须与你模型中使用到的参数保持一致，也即与default_config.yaml中的参数名称保持一致 |

**2.3.2创建训练作业**

”训练管理“-->”训练作业“--创建训练作业

![image-20210823114942949](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210823114942949.png)

创建训练作业名称，在我的算法中选择自己创建的算法，填写下面界面中对应的参数

![image-20210823115050328](C:\Users\任美香\AppData\Roaming\Typora\typora-user-images\image-20210823115050328.png)

参数说明

| 参数         | 说明                                                         |
| ------------ | ------------------------------------------------------------ |
| 名称         | 训练作业的名称，也可自定义                                   |
| 训练输入     | 点击”选择数据存储位置“按钮从你创建的obs桶中选择模型的训练数据 |
| 训练输出     | 选择存放模型输出的目录，如obs桶中的output目录                |
| 资源类型     | 选择Ascend                                                   |
| 规格         | Ascend: 1*Ascend 910(32GB) \| ARM:24核96GB                   |
| 作业日志路径 | 选择你创建的obs桶中的logs文件夹                              |

点击"提交"按钮开始进入训练

**2.3.3 训练输出文件**

训练完成后的输出文件如下

```
训练输出目录
  |- resnet-graph.meta
  |- 0-5_136.ckpt
  |- 0-10_136.ckpt
  |- ...
```

### 3.迁移学习指导

3.1.在obs桶中的output目录下创建一个文件夹pre_train，将预训练上传到obs该目录下

```
obs数据目录
  |---- XXXX   #obs桶的名称
       |----output
            |----pre_train
                 |----0-150_1251.ckpt
```

3.2 在Modelarts管理控制台，在左侧导航栏中选择"算法管理”创建算法，过程如上面已经讲过的训练过程，只是需要修改一些超参数

class_nums，增加checkpoint_url和checkpoint_file_path两个参数

参数设置如下：

```
num_classes = 10
checkpoint_url="obs//resnext101/output/pre_train/" ##.ckpt文件在obs桶中的目录，
checkpoint_file_path = /cache/checkpoint_path/xxx.ckpt
```

创建迁移学习算法

3.3. 按照上面讲的训练过程创建训练作业，进行迁移学习训练。

### 4 冻结模型

4.1先创建算法

在Modelarts管理控制台，在左侧导航栏中选择"算法管理”创建算法，过程如上面已经讲过的训练过程，只是需要修改一些超参数

class_nums，在创建算法的时候选择"export.py"启动文件，增加checkpoint_url和checkpoint_file_path两个参数

参数设置如下：

```
checkpoint_url="obs//resnext101/output/pre_train/" ##.ckpt文件在obs桶中的目录，
checkpoint_file_path = /cache/checkpoint_path/xxx.ckpt
file_name=  ##导出冻结模型的文件名
file_format=AIR ##导出模型的格式
```

4.2 创建训练作业

## [推理过程](#contents)

### 用法

在执行推理之前，需要通过export.py导出mindir文件。
目前仅可处理batch_Size为1。

```shell
#Ascend310 推理
bash run_infer_310.sh [MINDIR_PATH] [DATA_PATH] [DEVICE_ID]
```

`DEVICE_ID` 可选，默认值为 0。

### 结果

推理结果保存在当前路径，可在acc.log中看到最终精度结果。

```resnext50
Total data:50000, top1 accuracy:0.78462, top5 accuracy:0.94182
```

```resnext101
Total data:50000, top1 accuracy:0.79858, top5 accuracy:0.94716
```

# 模型描述

## 性能

### 训练性能

| 参数 | ResNeXt50 | |
| -------------------------- | ---------------------------------------------------------- | ------------------------- |
| 资源                   |  Ascend 910；CPU 2.60GHz，192核；内存 755GB；系统 Euler2.8              | NV SMX2 V100-32G          |
| 上传日期              | 2021-7-05                                           | 2021-07-05      |
| MindSpore版本          | 1.3.0                                                      | 1.3.0                     |
| 数据集 | ImageNet | ImageNet |
| 训练参数        | src/config.py                                           | src/config.py          |
| 优化器                  | Momentum                                                        | Momentum                 |
| 损失函数             | Softmax交叉熵 | Softmax交叉熵 |
| 损失                       | 1.76592 | 1.8965 |
| 准确率 | 78%(TOP1)                                                  | 77.8%(TOP1)               |
| 总时长                 | 7.8小时 （8卡） | 21.5小时 （8卡） |
| 调优检查点 | 192 M（.ckpt文件） | 192 M（.ckpt文件） |

#### 推理性能

| 参数                 |ResNeXt50                            |                           |                      |
| -------------------------- | ----------------------------- | ------------------------- | -------------------- |
| 资源                   | Ascend 910；系统 Euler2.8                    | NV SMX2 V100-32G          | Ascend 310           |
| 上传日期              | 2021-7-05                                           | 2021-07-05   | 2021-07-05      |
| MindSpore版本         | 1.3.0                         | 1.3.0                     | 1.3.0                |
| 数据集 | ImageNet， 1.2万 | ImageNet， 1.2万 | ImageNet， 1.2万 |
| batch_size                 | 1                             | 1                         | 1                    |
| 输出 | 概率 | 概率 | 概率 |
| 准确率 | acc=78.16%(TOP1)              | acc=78.05%(TOP1)          |                      |

| 参数                | ResNeXt101                      |
| ------------------- | --------------------------- |
| 资源            | Ascend 310; OS Euler2.8     |
| 上传日期        | 06/22/2021 (month/day/year) |
| MindSpore版本   | 1.2.0                       |
| 数据集             | ImageNet                    |
| batch_size          | 1                           |
| 输出             | 概率                    |
| 准确率            | TOP1: 79.85%, TOP5: 94.71%  |

# 随机情况说明

dataset.py中设置了“create_dataset”函数内的种子，同时还使用了train.py中的随机种子。

# ModelZoo主页

请浏览官网[主页](https://gitee.com/mindspore/mindspore/tree/master/model_zoo)。
