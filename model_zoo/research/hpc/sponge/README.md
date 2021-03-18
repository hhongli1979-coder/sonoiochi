# Sponge分子模拟实践

`Linux` `GPU` `分子模拟` `高级`

<!-- TOC -->

- [Sponge分子模拟实践](#Sponge分子模拟实践)
    - [概述](#概述)
    - [运行环境](#运行环境)
    - [模拟体系简介](#模拟体系简介)

    - [准备环节](#准备环节)
        - [准备输入文件](#准备输入文件)
    - [定义分子体系及运行](#定义分子体系及运行)
        - [模拟体系简介](#模拟体系简介)
        - [模拟参数设置](#模拟参数设置)
        - [模拟多肽水溶液体系示例](#模拟多肽水溶液体系示例)
            - [运行脚本](#运行脚本)
    - [性能表现](#性能表现)
    - [引用]


## 概述

分子模拟是指利用计算机以原子水平的分子模型来模拟分子结构与行为，进而模拟分子体系的各种物理、化学性质的方法。它是在实验基础上，通过基本原理，构筑起一套模型和算法，从而计算出合理的分子结构与分子行为。

近年来，分子模拟技术发展迅速并且在多个学科领域得到了广泛的应用。在药物设计领域，可用于研究病毒、药物的作用机理等；在生物科学领域，可用于表征蛋白质的多级结构与性质；在材料学领域，可用于研究结构与力学性能、材料的优化设计等；在化学领域，可用于研究表面催化及机理；在石油化工领域，可用于分子筛催化剂结构表征、合成设计、吸附扩散，可构建和表征高分子链以及晶态或非晶态本体聚合物的结构，预测包括共混行为、机械性质、扩散、内聚等重要性质。

SPONGE是北大高毅勤教授课题组开发的分子模拟库，具有高性能、模块化等特性。与华为MindSpore团队合作移植的MindSpore上SPONGE，可基于MindSpore图算融合、自动并行等特性，高效的完成传统分子模拟过程，同时也可利用MindSpore自动微分的特性，将神经网络等机器学习方法应用在传统分子模拟中，进行新方法的创新。

本篇教程将主要介绍如何GPU上，使用MindSpore内置的Sponge进行高性能分子模拟。
> 你可以在这里下载完整的示例代码：
<XXXXXXXXX> 。

示例代码目录结构

```shell
├── sponge
    ├── README.md
    ├── scripts
        ├── main.py                               # launch Simulation for SPONGE     
    ├── src
        ├── bond.py                              # bond module in SPONGE
        ├── angle.py                             # angle module in SPONGE
        ├── dihedral.py                          # dihedral module in SPONGE
        ├── nb14.py                              # nb14 module in SPONGE
        ├── Langevin_Liujian_md.py               # Langevin_Liujian_md module in SPONGE
        ├── lennard_jones.py                     # lennard_jones module in SPONGE
        ├── md_information.py                    # save md information module in SPONGE
        ├── neighbor_list.py                     # neighbor_list module in SPONGE
        ├── particle_mesh_ewald.py               # particle_mesh_ewald module in SPONGE
        ├── simulation_initial.py                # SPONGE simulation 



```

整体执行流程如下：

1. 准备分子模拟输入文件，加载数据，确定计算的分子体系；
2. 定义 SPONGE 模块初始化，确定计算流程；
3. 运行；



## 运行环境

- Hardware: GPU
    - Prepare hardware environment with GPU processor.
- Framework
    - [MindSpore](https://www.mindspore.cn/install/en)
- For more information, please check the resources below:
    - [MindSpore Tutorials](https://www.mindspore.cn/tutorial/training/en/master/index.html)
    - [MindSpore Python API](https://www.mindspore.cn/doc/api_python/en/master/index.html)

## 准备环节

实践前，确保已经正确安装MindSpore。如果没有，可以通过[MindSpore安装页面](https://www.mindspore.cn/install)安装MindSpore。

### 准备输入文件

下载输入文件，将文件解压分别存放到本地工作区的`sponge`路径下。

目录结构如下：

```text
└─sponge
    ├─sponge_in
    │      NVT_290_200ns.in           # specific MD simulation setting
    │——ala.parm7                      # topology file include atom & residue & bond & nonbond information
    │——ala_350_cool_290.rst7          # restart file record atom coordinate & velocity and box information 
    │——main.py                        # Sponge core

```

## 定义分子体系及运行

### 模拟体系简介

模拟体系为丙氨酸三肽水溶液体系，其由以下成分组成
&nbsp;
* 丙氨酸三肽分子（ff14sb力场）
* 756个水分子组成的水盒子 （TIP3P水模型）
![体系可视化图片](https://images.gitee.com/uploads/images/2021/0318/091921_d24256ee_8142020.png "图片1.png")
&nbsp;

建模过程由AmberTools中自带的tleap完成，具体教程可以参见Sponge教程（https://sponge.cn/Tutorial(not done)）

### 模拟参数设置
```text
NVT 290k
   mode = 1,                              # Simulation mode ; mode=1 for NVT ensemble
   dt= 0.001,                             # Time step in picoseconds (ps). The time length of each MD step
   step_limit = 200000000,                # Total step limit, number of MD steps run
   thermostat=0,                          # Thermostat for temperature ; thermostat=0 for Langevin thermostat
   langevin_gamma=1.0,                    # Gamma_ln for Langevin thermostat represents coupling strength between thermostat and system
   target_temperature=290.,               # Target temperature
   write_information_interval=1000,       # Output frequency 

   amber_irest=1,                         # Input style ;  amber_irest=1 for using amber style input & rst7 file contains veclocity
   cut=10.0,                              # Nonbonded cutoff distance in Angstroms


```

### 模拟多肽水溶液体系示例
高毅勤教授组使用SPONGE模拟模拟丙氨酸三肽在溶液中的折叠，相比之前软件+插件的方案，SPONGE具有性能及易用的优势。

#### 运行脚本
```text
    python main.py --i /sponge_in/NVT_290_200ns.in --amber_parm ala.parm7 --c ala_350_cool_290.rst7 --r ala_NVT_290_200ns.rst7 --x ala_NVT_290_200ns.dat --o ala_NVT_290_200ns.out --box ala_NVT_290_200ns.mdbox
```
* -i 为MD模拟的in文件，控制模拟过程
* -amber_parm 为MD模拟体系的拓扑文件
* -c 为我们输入的初始坐标文件
* -r 为我们模拟输出的坐标文件
* -x 为我们模拟输出的轨迹文件，其格式为二进制格式
* -o 为我们模拟输出的记录文件，其记录了输出每步的能量等信息
* -box 为我们模拟输出记录体系体积的记录文件，其记录了每步的体积

<div style='display: none'>

#### 运行结果
运行结束后，根据前文叙述我们已经得到了轨迹文件 ala_NVT_290_200ns.dat 及md输出文件 ala_NVT_290_200ns.out, 而体系能量变化被记录在了 out 文件中。ala_NVT_290_200ns.out 可以看到
```text
_steps_ _TEMP_ _TOT_POT_ENE_ _BOND_ENE_ _ANGLE_ENE_ _DIHEDRAL_ENE_ _14LJ_ENE_ _14CF_ENE_ _LJ_ENE_ _CF_PME_ENE_
   1000 283.55      -6010.36    1290.05        7.38           4.15       2.86      48.16 1331.56     -8694.52
   2000 284.28      -6029.00    1239.42       12.70           3.94       3.37      47.34 1298.27     -8634.04
   3000 281.37      -6076.29    1170.75        4.36           5.77       2.99      47.38 1281.29     -8588.83
   ...
```
其中记录了模拟过程中输出的各类能量, 分别是步骤（steps），温度（TEMP），总能量（TOT_POT_E），键长（_BOND_ENE_），键角（_ANGLE_ENE_），二面角相互作用（_DIHEDRAL_ENE_），
非键相互作用，其包含静电力及Leonard-Jones相互作用
</div>

## 性能表现

| Parameters                 |   GPU |
| -------------------------- |---------------------------------- |
| Resource                   | GPU(GTX 1060)，Memory 6G
| uploaded Date              |
| MindSpore Version          |
| Simulation system          | Alanine tripeptide in 756 water
| Force filed                | ff14sb for Alanine tripeptide & TIP3P model for water
| Atom Numbers               | 1987 
| Total step                 | 200000000
| dt                         | 1 fs
| Outputs                    | trajectory file & output file & box file & restart file
| Speed                      | 256.365692 ns/day
| Total time                 | 18 hours 45 mins
| Scripts                    | [Link](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/research/hpc/ocean_model)

## 引用
