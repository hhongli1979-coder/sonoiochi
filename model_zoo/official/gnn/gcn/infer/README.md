# 测试报告

## 推理脚本及样例代码

```shell
.
├── infer                # MindX高性能预训练模型新增  
│   └── README.md        # 离线推理文档
│   ├── convert          # 转换om模型命令脚本
│   ├── data             
│   │   ├── model        # 模型文件
│   │   └── input        # 模型输入数据集
│   │   └── config       # 模型相关配置文件（pipeline）
│   ├── mxbase           # 基于mxbase推理
│   │   ├── citeseer_infer.cpp
│   │   ├── cora_infer.cpp            
│   │   ├── run.sh
│   └── sdk              # 基于sdk run包推理
│   │   ├── main_infer.py
│   │   ├── run.sh
│   └── util             # 工具包
```
## 转换模型
```text
cd ./infer/convert
# 对Cora模型进行转换
sh run.sh cora
# 对Citeseer模型进行转换
sh run.sh citeseer
```
## 启动SDK推理
```text
cd ./infer/sdk
# 通过 vim run.sh 更改 MX_SDK_HOME 路径, MX_SDK_HO 设置为 MX_SDK 安装路径
# 对Cora数据集进行推理
sh run.sh cora
# 对Citeseer数据集进行推理
sh run.sh citeseer
```
## 启动MxBase推理
```text
cd ./infer/mxbase
# 通过 vim run.sh 更改 MX_SDK_HOME 路径, MX_SDK_HO 设置为 MX_SDK 安装路径
# 对Cora数据集进行推理
sh run.sh cora
# 对Citeseer数据集进行推理
sh run.sh citeseer
```

## 推理应用测试

本项目使用gitee网站[mindspore](https://gitee.com/mindspore/mindspore/tree/r1.3/model_zoo/official/nlp/textcnn/) r1.2 版本提供的训练代码 ，在910服务器上训练 epochs=200 的模型，用于本推理过程。本人操作时冻结的checkpoint文件对应的测试输出精度为0.818/0.713， 使用本代码进行SDK推理及mxbase推理时统计精度为0.818/0.713，与训练模型保持了一致。

1、MindX SDK推理

推理精度及性能统计结果如下：

```bash
# cora 数据集
adj.txt shape : [1, 7333264]
Send successfully!
feature.txt shape : [1, 3880564]
Send successfully!
============================  Infer Result ============================
Pred_label  label:[3 4 4 ... 1 3 3]
Infer acc:0.818000
=======================================================================
I0913 12:15:27.282696 230520 MxsmStream.cpp:720] Begin to destroy stream(gcn).
I0913 12:15:27.282829 230520 MxsmStream.cpp:776] Send custom eos to the Stream successfully.
I0913 12:15:27.282997 230520 MxsmStream.cpp:782] Send eos to the Stream successfully.
I0913 12:15:27.283041 230520 MxsmStream.cpp:788] Flushes the Stream data successfully.

# citeseer 数据集
adj.txt shape : [1, 10969344]
Send successfully!
feature.txt shape : [1, 12264336]
Send successfully!
============================  Infer Result ============================
Pred_label  label:[3 1 5 ... 3 1 5]
Infer acc:0.713000
=======================================================================
I0913 12:17:04.869657 230570 MxsmStream.cpp:720] Begin to destroy stream(gcn).
I0913 12:17:04.869745 230570 MxsmStream.cpp:776] Send custom eos to the Stream successfully.
I0913 12:17:04.869858 230570 MxsmStream.cpp:782] Send eos to the Stream successfully.
I0913 12:17:04.869911 230570 MxsmStream.cpp:788] Flushes the Stream data successfully.
```

2、mxBase推理

```bash
# cora 数据集
node_nums=2708
class_nums=7
============================  Infer Result ============================
Infer acc:0.818
=======================================================================
I0914 04:41:45.136170 44822 MxsmStream.cpp:688] Begin to destroy stream(gcn).
I0914 04:41:45.136253 44822 MxsmStream.cpp:743] Send custom eos to the Stream successfully.
I0914 04:41:45.136407 44822 MxsmStream.cpp:749] Send eos to the Stream successfully.
I0914 04:41:45.136466 44822 MxsmStream.cpp:755] Flushes the Stream data successfully.

# citeseer 数据集
node_nums=3312
class_nums=6
============================  Infer Result ============================
Infer acc:0.713
=======================================================================
I0914 04:42:46.791231 45207 MxsmStream.cpp:688] Begin to destroy stream(gcn).
I0914 04:42:46.791312 45207 MxsmStream.cpp:743] Send custom eos to the Stream successfully.
I0914 04:42:46.791458 45207 MxsmStream.cpp:749] Send eos to the Stream successfully.
I0914 04:42:46.791514 45207 MxsmStream.cpp:755] Flushes the Stream data successfully.
```


