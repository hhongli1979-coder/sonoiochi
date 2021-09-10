# MindSpore RL

[View English](./README.md)

<!-- TOC -->

- MindSpore RL
    - [概述](#概述)
    - 安装
        - [pip安装](#pip安装)
        - [源码编译安装](#源码编译安装)
    - [快速入门](#快速入门)
    - 文档
        - [开发者教程](#开发者教程)
    - 社区
        - [治理](#治理)
        - [交流](#交流)
    - [贡献](#贡献)
    - [许可证](#许可证)

<!-- /TOC -->

## 概述

MindSpore RL是一个支持多智能体算法分布式训练的开源强化学习框架。MindSpore RL提供了一套清晰的API抽象用来实现强化学习算法，这套API把算法从部署和执行中解耦出来，其中包含了算法加速，并行度和集群间的分布式计算。MindSpore RL把强化学习算法编译成一系列的计算图，然后通过MindSpore框架在CPUs, GPUs和Ascend上更高效的运行。MindSpore RL的架构在如下展示:

![MindSpore_RL_Architecture](docs/mindspore_rl_architecture.svg)

### 未来计划

当前Release版本提供了一个能够支持用户实现强化学习算法并把算法编译成MindSpore计算图的稳定API，但是目前还不支持更多的高级特性如算法的分布式和并行执行，以及多智能体场景下的智能体合作和竞争 —— 未来的MindSpore RL的发布将会支持这些特性。

## 安装

MindSpore-RL依赖MindSpore训练推理框架，安装完[MindSpore](https://gitee.com/mindspore/mindspore#%E5%AE%89%E8%A3%85)，再安装MindSpore-RL。可以采用pip安装或者源码编译安装两种方式。

### pip安装

//FIXME: 更新versions页面

使用pip命令安装，请从[MindSpore-RL下载页面](https://www.mindspore.cn/versions)下载并安装whl包。

//FIXME: 确定Reinforcement安装包名，及发布路径

```shell
pip install https://ms-release.obs.cn-north-4.myhuaweicloud.com/{version}/Rl/{arch}/mindspore_rl-{version}-py3-none-any.whl --trusted-host ms-release.obs.cn-north-4.myhuaweicloud.com -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> - 在联网状态下，安装whl包时会自动下载MindSpore-RL安装包的依赖项（依赖项详情参见requirement.txt），其余情况需自行安装。
> - `{version}`表示MindSpore-RL版本号，例如下载0.1.0版本MindSpore-RL时，`{version}`应写为0.1.0。

### 源码编译安装

下载[源码](https://gitee.com/mindspore/reinforcement)，下载后进入`reinforcement`目录。

```shell
bash build.sh
pip install output/mindspore_rl-0.1-py3-none-any.whl
```

其中，`build.sh`为`reinforcement`目录下的编译脚本文件。

### 验证是否成功安装

执行以下命令，验证安装结果。导入Python模块不报错即安装成功：

```python
import mindspore_rl
```

## 快速入门

//FIXME: 确定链接准确性

以一个简单的算法[Deep Q-Learning (DQN)](https://www.mindspore.cn/reinforcement/docs/en/r1.3/dqn.md) 示例，演示MindSpore RL如何使用。

## 文档

### 开发者教程

//FIXME: 确定链接准确性

有关安装指南、教程和API的更多详细信息，请参阅[用户文档](https://www.mindspore.cn/mindspore-rl)。

## 社区

### 治理

查看MindSpore如何进行[开放治理](https://gitee.com/mindspore/community/blob/master/governance.md)。

### 交流

- [MindSpore Slack](https://join.slack.com/t/mindspore/shared_invite/zt-dgk65rli-3ex4xvS4wHX7UDmsQmfu8w) 开发者交流平台。

## 贡献

欢迎参与贡献。

## 许可证

[Apache License 2.0](https://gitee.com/mindspore/serving/blob/master/LICENSE)
