# Description

This readme file is to show how to train SEnet on modelarts and use CKPT to output AIR file

# OBS preparation

You should create a new obs bucket named se-net and Create the following folder in the bucket.

```shell
se-net
├── code                         #  Store SE-net code
├── output                       #  Store result of train on Modelarts
├── output_exportAIR             #  Store result of export on Modelarts
  └── result                     #  Store CKPT and AIR
├── dataset                      #  Store the data set
├── log                          #  Store the log file
└── log_exportAIR                #  Store the exportAIR_log file
```

Then put SE-net code exclude folder `infer` and `modelarts` in obs `code` folder and then move all files located in project `modelarts` folder into `code` directory. and put the ImageNet2012 dataset into `dataset` folder.

# Dataset

Dataset used: [ImageNet2012](http://www.image-net.org/)

- Dataset size 224*224 colorful images in 1000 classes
    - Train：1,281,167 images  
    - Test： 50,000 images
- Data format：jpeg
    - Note：Data will be processed in dataset.py

# Train on ModelArts

- The parameters should be set as follows：

  算法来源 -> 常用框架：  
  AI引擎：Ascend-Powered-Engine,  Mindspore-1.2.0-python3.7-aarch64

  代码目录：e.g.  /se-net/code/

  启动文件：e.g.  /se-net/code/**start_train.py**

  数据来源 -> 数据存储位置：e.g.  /xj-dataset/imagenet2012/train/

  训练输出位置：e.g.  /se-net/output/

  运行参数:

  ```bash
  train_url = /se-net/output/
  data_url = /xj-dataset/imagenet2012/train/
  pre_trained = false
  ```


  作业日志路径：e.g. /se-net/log/

  The CKPT will store in `output/result/`

- **note:** 
  - `pre_trained` is a hyper parameter.
  - If you want to use the CKPT file existed to resume train. you should put the CKPT file to  `output/result/`, and then should set the parameter `pre_trained` to CKPT file **name**. (e.g. `pre_trained = resnet-1_20.ckpt`) and then modify the parameter `pretrain_epoch_size` in `config.py`
  - If not, you should set `pre_trained = false`

# Export AIR on ModelArts

- If you want to export AIR file, you must have the model CKPT. and then put the CKPT file into OBS folder `output_exportAIR/result`

- The parameters should be set as follows：

  算法来源 -> 常用框架：  
  AI引擎：Ascend-Powered-Engine,  Mindspore-XXX-pythonXXX-aarch64

  代码目录：e.g.  /se-net/code/

  启动文件：e.g.  /se-net/code/**start_exportAIR.py**

  数据来源 -> 数据存储位置：e.g.  /xj-dataset/imagenet2012/train/  (**note**: not used)

  训练输出位置：e.g.  /se-net/output_exportAIR/

  运行参数:

  ```bash
  train_url = /se-net/output/
  data_url = /xj-dataset/imagenet2012/train/
  ckpt_name = XXX.ckpt 
  ```
  

  作业日志路径：e.g. /se-net/log_exportAIR/

  The AIR file will store in `output_exportAIR/result/`

- **note:**  
  - export AIR file only depend the `CKPT` file, the dataset in exportAIR action is not used. so you could not upload the imagenet2012 dataset.   
  - ckpt_name是一个**超参**,要求提供CKPT的文件名字：e.g. ckpt_name = senet_imagenet.ckpt

# Note
- You **must** set the parameter `save_checkpoint_path` to `/cache/result`. More special parameters you can modify in the `src/config.py` file. config parameter default:
  ```bash
    "class_num": 1001,
    "batch_size": 256,
    "loss_scale": 1024,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "epoch_size": 90,
    "pretrain_epoch_size": 0,
    "save_checkpoint": True,
    "save_checkpoint_epochs": 5,
    "keep_checkpoint_max": 90,
    "save_checkpoint_path": "./",
    "warmup_epochs": 0,
    "lr_decay_mode": "linear",
    "use_label_smooth": True,
    "label_smooth_factor": 0.1,
    "lr_init": 0,
    "lr_max": 0.8,
    "lr_end": 0.0
  ```
- If you want to fast to acquire a **CKPT** file to inference, I suggest you set the `epoch_size` to 1 and `save_checkpoint_epochs` also to 1. because Modelarts only transport the file when train is finish.
- Beacuse there is a conflict of the mindspore version between the Modelarts and project. so if you want to run in Modelarts, you need to replace all `LossBase` in the `src/CrossEntropySmooth.py` with `_Loss`
# ModelZoo Homepage

 Please check the official [homepage](https://gitee.com/mindspore/mindspore/tree/master/model_zoo).
