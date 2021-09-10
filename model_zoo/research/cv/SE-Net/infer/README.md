# Description

This README file is to show how to inference SEnet by mxBase and mindX-SDK

# Environment Preparation

- (ALL Required) You should put `infer` folder into **Server Environment**  not must in subfolder of mxVision.
- (Convert Required) You must configure the environment variables correctly like [here](https://support.huaweicloud.com/atctool-cann503alpha1infer/atlasatc_16_0004.html), if you use docker you may skip this step.
- (mxBase mindX-SDK Required) You must config the environment parameter. for example:

    ```bash
    export MX_SDK_HOME="/home/data/xj_mindx/mxVision"
    export ASCEND_HOME=/usr/local/Ascend
    export ASCEND_VERSION=nnrt/latest
    export ARCH_PATTERN=.
    export MXSDK_OPENSOURCE_DIR=/home/data/xj_mindx/mxVision/opensource
    export LD_LIBRARY_PATH="${MX_SDK_HOME}/lib/plugins:${MX_SDK_HOME}/opensource/lib64:${MX_SDK_HOME}/lib:${MX_SDK_HOME}/lib/modelpostprocessors:${MX_SDK_HOME}/opensource/lib:/usr/local/Ascend/nnae/latest/fwkacllib/lib64:${LD_LIBRARY_PATH}"
    export ASCEND_OPP_PATH="/usr/local/Ascend/nnae/latest/opp"
    export ASCEND_AICPU_PATH="/usr/local/Ascend/nnae/latest"
    ```



# Model Convert

we offer a bash file `ATC_AIR_2_OM.sh`  that can help you to easy convert model from AIR to OM, it was placed in `convert` . for example:

```bash
bash ATC_AIR_2_OM.sh --model=senet.air --output=../data/model/senet_opencv --insert_op_conf=aipp_opencv.cfg
```

If you want to see the help message of the bash file, you can use:

```bash
bash ATC_AIR_2_OM.sh --help
```

You will see the help and the default setting of the args.

# Input image

You must put the **Imagenet2012/val** into `data` folder.and put the dataset after processed into `data/input`. 

e.g. **Original**

```shell
val
├── n15075141
  ├── ILSVRC2012_val_00000001.JPEG
  ├── ILSVRC2012_val_00000002.JPEG                       
  ├── ...			 
  └── ILSVRC2012_val_00000054.JPEG
├── n15075142
  ├── ILSVRC2012_val_00000055.JPEG
  ├── ILSVRC2012_val_00000056.JPEG                       
  ├── ...			 
  └── ILSVRC2012_val_00000100.JPEG
├── n15075143
├── ...
└── n15075144
```

**Procession:** we offer a bash file (`convert/dataprocess.sh`) to process the dataset:

```bash
bash dataprocess.sh ../data/val ../data/input
```

e.g. **Processed**

```shell
input
├── ILSVRC2012_val_00000001.JPEG                         
├── ILSVRC2012_val_00000002.JPEG                       
├── ILSVRC2012_val_00000003.JPEG			 
├── ILSVRC2012_val_00000004.JPEG
├── ...
└── ILSVRC2012_val_00050000.JPEG
```


# Infer by mxBase

You should put OM file into `data/model`, then you need build the project by `build.sh`, for example:

```bash
cd mxbase
bash build.sh
```

if success, you should see a new file named `senet`, then you can use command to infer:

```bash
./senet ../data/input
```

Inference result will store in folder `result`. 

# Infer by mindX-SDK

if you want to infer by mindx-SDK, you should enter the folder `infer/sdk` and then use the shell command:

```bash
bash run.sh ../data/input/ ./result
```

you will acquire the inference result in folder `result`. 

# Calculate Inference Precision

We offer a python file to calculate the precision.

```bash
python calPrecision.py --result_path=./XXX/result --data_path=./data/val
```

**note:** 
- XXX can be `mxbase` or `sdk`
- `--data_path` is the `imagenet2012/val` not after processed. 

# Self-Inspection Report

- We have obtained the following result through mindX-SDK and mxBase inference:
    || Image Nums |Top1 Correct Nums|Top5 Correct Nums| Top1 Accuracy  | Top5 Accuracy  |
    |:----:| :----:|:----:|:----:| :----: | :----: | 
    |mindX-SDK| 49677 |38573|46670| 0.7765 |0.9395  |
    |mxBase| 49677 |38573|46670|0.7765 | 0.9395  |


- The model precision in train:

    | | Top1 Accuracy  | Top5 Accuracy  |
    | :----: | :----: | :----: | 
    | Train | 0.7776 |0.9391  |


# ModelZoo Homepage

 Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).
