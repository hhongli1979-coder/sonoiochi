### PFNN描述

### 模型架构

### 数据集

### 环境要求

- 硬件

  - GPU(可选)
  - CPU

- 软件

  - python3
  - mindspore
  - numpy

  ```shell
  pip install -r requirement.txt
  ```

  

### 文件说明

```shell
.
├── Data         
│   ├── Data.py       #产生数据
│   ├── __init__.py
│   └── __pycache__
│       ├── Data.cpython-37.pyc
│       └── __init__.cpython-37.pyc
├── evaler.py         #评估脚本
├── eval.sh           #评估运行脚本
├── main.py           #训练入口脚本
├── optimal_state     #F和G网络参数
│   ├── optimal_state_f_pfnn.ckpt  
│   └── optimal_state_g_pfnn.ckpt
├── README
├── requirement       #依赖环境
├── run.sh            #训练运行脚本
└── src
    ├── DataSet.py    #产生数据集
    ├── eval.py       #评估调用的脚本
    ├── __init__.py
    ├── model.py      #模型
    ├── __pycache__
    │   ├── DataSet.cpython-37.pyc
    │   ├── eval.cpython-37.pyc
    │   ├── __init__.cpython-37.pyc
    │   ├── model.cpython-37.pyc
    │   └── train.cpython-37.pyc
    └── train.py     #训练脚本
```



### 脚本说明

#### 脚本参数

```
problem            问题类型    默认 1 Anisotropic Diffusion
bound              区域边界    默认 [-1.0,1.0,-1.0,1.0]
g_epochs           G网络训练的epoch 默认 6000
f_epochs           F网络训练的epoch 默认 6000
g_lr               G网络训练的学习率 默认 0.01
f_lr               F网络训练的学习率 默认 0.01
use_cuda           是否使用GPU      默认 TRUE
g_path             G网络参数存放位置
f_path             F网络存放位置
```

#### 脚本使用

```shell
bash run.sh
bash eval.sh
```