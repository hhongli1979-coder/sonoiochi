# 使用联邦学习服务器Demo(LeNet模型)

<!-- TOC -->

- [使用联邦学习服务器Demo(LeNet模型)](#使用联邦学习服务器Demo(LeNet模型))
    - [概述](#概述)
    - [使用方法](#使用方法)
        - [1.安装MindSpore](#1.安装MindSpore)
        - [2.启动Scheduler](#2.启动Scheduler)
        - [3.启动Server](#3.启动Server)
        - [4.停止联邦学习](#4.停止联邦学习)
    - [重点参数描述](#重点参数描述)

<!-- /TOC -->

- 联邦学习详细设计文档可联系z00425161获取，本文档仅描述本Demo的使用方法，并不代表最终商用交付时的用法。

## 概述

联邦学习物理架构如图所示：

<img src='./framework.png' align='middle'/>

- 在联邦学习服务器侧，有两种角色的MindSpore进程：`Scheduler`和`Server`。

### 1. Scheduler

Scheduler的作用是协助服务器组网，帮助Server互相感知对方，在一个联邦学习任务中，Scheduler只有一个，与Server通过TCP连接，使用私有协议通信。对内开放TCP端口。

### 2. Server

`Server`为执行联邦学习任务的主体，在一个联邦学习任务中，`Server`可以有多个(用户可配置)，`Server`间通过TCP连接，使用私有协议通信。对内开放TCP端口，对外开放HTTP端口用于端侧设备连接。

## 使用方法

MindSpore作为一个机器学习框架，所有任务都通过Python脚本启动。为了便于部署，联邦学习**复用**了MindSpore的训练脚本，用户只需要使用相同的脚本，通过传递不同的配置项，启动不同角色的MindSpore进程。

### 1.安装MindSpore

执行如下指令安装MindSpore，MindSpore安装依赖请参考[官网](https://www.mindspore.cn/install)：

```sh
pip uninstall mindspore -y && pip install mindspore-1.2.0-cp37-cp37m-linux_x86_64.whl
```

### 2.启动Scheduler

`run_mobile_sched.py`是为用户启动`Scheduler`而提供的Python脚本，并支持通过`argparse`传参修改配置。执行指令如下，代表启动本次联邦学习任务的`Scheduler`，其TCP端口为6667，联邦学习HTTP服务端口为6668，`Server`数量为4个：

```sh
python run_mobile_sched.py --scheduler_port=6667 --fl_server_port=6668 --server_num=4
```

### 3.启动Server

`run_mobile_server.py`是为用户启动若干`Server`而提供的Python脚本，并支持通过`argparse`传参修改配置。执行指令如下，代表启动本次联邦学习任务的`Server`，其TCP端口为6667，联邦学习HTTP服务端口为6668，`Server`数量为4个，联邦学习任务正常进行需要的端侧设备数量为8个：

```sh
python run_mobile_server.py --scheduler_port=6667 --fl_server_port=6668 --server_num=4 --start_fl_job_cnt=8
```

- 执行[1](#1.启动Scheduler)，[2](#2.启动Server)两步后，`Server`则可以接受端侧设备上报的联邦学习请求，其中，本联邦学习任务IP为部署`run_mobile_server.py`脚本所在的服务器IP，HTTP端口使用6668至6671。

- `run_mobile_sched.py`和`run_mobile_server.py`可以部署在不同服务器，但`run_mobile_server.py`目前将若干`Server`部署在相同服务器。

### 4.停止联邦学习

由于目前`Scheduler`没有开放HTTP端口接受RESTful请求来控制联邦学习服务器停止，扩缩等操作，我们暂时采用`finish_mobile.py`用于停止联邦学习服务器，执行如下指令来停止[1](#1.启动Scheduler)，[2](#2.启动Server)两步启动的服务器，其中`scheduler_port`传参和启动服务器时的传参保持一致：

```sh
python finish_mobile.py --scheduler_port=6667
```

可看到结果：

```sh
killed $PID1
killed $PID2
killed $PID3
killed $PID4
killed $PID5
killed $PID6
killed $PID7
killed $PID8
```

## 重点参数描述

联邦学习中参数项较多，这里只列举了执行本Demo需要设置的参数项，若对其他参数感兴趣，则可以研读脚本代码。

- `scheduler_port`：联邦学习`Scheduler`的TCP端口，只会对`Server`开放，用于组网。

- `fl_server_port`：联邦学习`Server`开放的HTTP端口，在启动脚本`run_mobile_server.py`中，会根据`Server`的序号自动累加，如设置`server_num`为4，设置`fl_server_port`为6668，则端口6668至6671会分别被4个`Server`占用，与端侧设备交互。

- `server_num`：`Server`的数量，数量设置越多，则本联邦学习可以接受的端侧设备接入则越多(`Server`消息吞吐量等性能数据还在测试中)

- `start_fl_job_cnt`：联邦学习业务相关，代表着本次任务要求的端侧设备的数量。

- `iteration_num`：联邦学习迭代次数，可以理解为每个端侧设备和`Server`交互的次数。

- `epoch_num`：每个端侧设备本地训练次数，端侧设备在训练`epoch_num`次后与`Server`交互进行联邦学习。
